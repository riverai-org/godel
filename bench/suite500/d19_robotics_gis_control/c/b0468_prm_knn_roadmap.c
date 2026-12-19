#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_NODES = 600, K_NN = 10, MAX_EDGES = 12000 };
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
typedef struct { double x, y; } Pt2;
typedef struct { size_t to; double w; size_t next; } AdjEdge;
typedef struct { double d; size_t u; } HeapEntry;

static inline bool point_free(double x, double y, const Circle *restrict obs, size_t n_obs) {
  for (size_t i = 0; i < n_obs; i++) {
    double dx = x - obs[i].x, dy = y - obs[i].y;
    if (dx * dx + dy * dy <= obs[i].r2) return false;
  }
  return true;
}

static inline bool segment_free(Pt2 a, Pt2 b, const Circle *restrict obs, size_t n_obs) {
  double vx = b.x - a.x, vy = b.y - a.y;
  double len2 = vx * vx + vy * vy;
  double inv = len2 > 1.0e-12 ? 1.0 / len2 : 0.0;
  for (size_t i = 0; i < n_obs; i++) {
    Circle c = obs[i];
    double t = ((c.x - a.x) * vx + (c.y - a.y) * vy) * inv;
    if (t < 0.0) t = 0.0;
    else if (t > 1.0) t = 1.0;
    double dx = a.x + t * vx - c.x, dy = a.y + t * vy - c.y;
    if (dx * dx + dy * dy <= c.r2) return false;
  }
  return true;
}

static inline size_t h_push(HeapEntry *restrict heap, size_t hlen, HeapEntry e) {
  size_t i = hlen;
  heap[i] = e;
  while (i > 0) {
    size_t p = (i - 1) / 2;
    if (heap[i].d < heap[p].d || (heap[i].d == heap[p].d && heap[i].u < heap[p].u)) {
      HeapEntry tmp = heap[p]; heap[p] = heap[i]; heap[i] = tmp;
      i = p;
    } else break;
  }
  return hlen + 1;
}

static inline HeapEntry h_pop(HeapEntry *restrict heap, size_t *restrict hlen) {
  HeapEntry top = heap[0];
  size_t nl = --(*hlen);
  heap[0] = heap[nl];
  size_t i = 0;
  for (;;) {
    size_t l = i * 2 + 1, r = l + 1, sm = i;
    if (l < nl && (heap[l].d < heap[sm].d || (heap[l].d == heap[sm].d && heap[l].u < heap[sm].u))) sm = l;
    if (r < nl && (heap[r].d < heap[sm].d || (heap[r].d == heap[sm].d && heap[r].u < heap[sm].u))) sm = r;
    if (sm == i) break;
    HeapEntry tmp = heap[sm]; heap[sm] = heap[i]; heap[i] = tmp;
    i = sm;
  }
  return top;
}

static size_t build_prm(const Pt2 *restrict pts, size_t n, const Circle *restrict obs, size_t n_obs,
                        size_t *restrict head, AdjEdge *restrict edges) {
  for (size_t i = 0; i < n; i++) head[i] = MAX_EDGES;
  size_t ec = 0;
  double best_d[K_NN];
  size_t best_i[K_NN];
  for (size_t i = 0; i < n; i++) {
    for (size_t k = 0; k < K_NN; k++) { best_d[k] = 1.0e30; best_i[k] = n; }
    Pt2 pi = pts[i];
    for (size_t j = 0; j < n; j++) {
      if (j == i) continue;
      double dx = pts[j].x - pi.x, dy = pts[j].y - pi.y;
      double d2 = dx * dx + dy * dy;
      if (d2 < best_d[K_NN - 1]) {
        size_t pos = K_NN - 1;
        while (pos > 0 && d2 < best_d[pos - 1]) {
          best_d[pos] = best_d[pos - 1];
          best_i[pos] = best_i[pos - 1];
          pos--;
        }
        best_d[pos] = d2;
        best_i[pos] = j;
      }
    }
    for (size_t k = 0; k < K_NN; k++) {
      size_t j = best_i[k];
      if (j < n && i < j && ec + 2 <= MAX_EDGES && segment_free(pi, pts[j], obs, n_obs)) {
        double w = sqrt(best_d[k]);
        edges[ec] = (AdjEdge){j, w, head[i]}; head[i] = ec++;
        edges[ec] = (AdjEdge){i, w, head[j]}; head[j] = ec++;
      }
    }
  }
  return ec;
}

static double dijkstra(size_t n, size_t src, size_t dst, const size_t *restrict head,
                       const AdjEdge *restrict edges, double *restrict dist, uint8_t *restrict done,
                       HeapEntry *restrict heap) {
  for (size_t i = 0; i < n; i++) { dist[i] = 1.0e30; done[i] = 0; }
  dist[src] = 0.0;
  size_t hlen = h_push(heap, 0, (HeapEntry){0.0, src});
  while (hlen > 0) {
    HeapEntry top = h_pop(heap, &hlen);
    size_t u = top.u;
    if (done[u]) continue;
    done[u] = 1;
    if (u == dst) return dist[dst];
    for (size_t ei = head[u], cnt = 0; ei < MAX_EDGES && cnt < 64; ei = edges[ei].next, cnt++) {
      AdjEdge e = edges[ei];
      double nd = dist[u] + e.w;
      if (nd < dist[e.to]) {
        dist[e.to] = nd;
        if (hlen < n * 6) hlen = h_push(heap, hlen, (HeapEntry){nd, e.to});
      }
    }
  }
  return 1.0e9;
}

static uint64_t run_prm_bench(size_t rounds, size_t queries) {
  Circle obs[20];
  Pt2 pts[N_NODES];
  size_t head[N_NODES];
  AdjEdge *restrict edges = (AdjEdge *)malloc(MAX_EDGES * sizeof(AdjEdge));
  double dist[N_NODES];
  uint8_t done[N_NODES];
  HeapEntry *restrict heap = (HeapEntry *)malloc(N_NODES * 6 * sizeof(HeapEntry));
  uint64_t rng = 0x9310978000000031ULL, h = FNV_OFFSET;
  for (size_t r = 0; r < rounds; r++) {
    for (size_t i = 0; i < 20; i++) {
      rng = splitmix64(rng); double cx = 12.0 + rand_u01(rng) * 76.0;
      rng = splitmix64(rng); double cy = 12.0 + rand_u01(rng) * 76.0;
      rng = splitmix64(rng); double rad = 3.0 + rand_u01(rng) * 4.5;
      obs[i] = (Circle){cx, cy, rad * rad};
    }
    size_t cnt = 0;
    for (size_t it = 0; it < N_NODES * 4 && cnt < N_NODES; it++) {
      rng = splitmix64(rng); double x = 2.0 + rand_u01(rng) * 96.0;
      rng = splitmix64(rng); double y = 2.0 + rand_u01(rng) * 96.0;
      if (point_free(x, y, obs, 20)) pts[cnt++] = (Pt2){x, y};
    }
    size_t ec = build_prm(pts, cnt, obs, 20, head, edges);
    double q_sum = 0.0;
    for (size_t q = 0; q < queries; q++) {
      size_t s = (q * 17) % cnt, g = (q * 53 + 19) % cnt;
      double d = dijkstra(cnt, s, g, head, edges, dist, done, heap);
      if (d < 1.0e6) q_sum += d;
    }
    h = fnv_u64(h, (uint64_t)ec);
    h = fnv_u64(h, quantize(q_sum, 100.0));
  }
  free(edges);
  free(heap);
  return h;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t checksum = run_prm_bench(8, 40);
  uint64_t t1 = clock_ns();
  printf("RESULT b0468_prm_knn_roadmap checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
