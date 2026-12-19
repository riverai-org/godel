#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { GRID_W = 64, GRID_H = 64, CELLS = 4096 };
static const uint32_t INF = 100000000U;
static const uint64_t FNV_OFFSET = 14695981039346656037ULL;
static const uint64_t FNV_PRIME = 1099511628211ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline uint32_t u32_min(uint32_t a, uint32_t b) { return a < b ? a : b; }

static inline uint32_t manhattan(size_t a, size_t b) {
  size_t ax = a % GRID_W, ay = a / GRID_W, bx = b % GRID_W, by = b / GRID_W;
  size_t dx = ax >= bx ? ax - bx : bx - ax;
  size_t dy = ay >= by ? ay - by : by - ay;
  return (uint32_t)(dx + dy);
}

typedef struct { uint32_t k1, k2; } Key;
typedef struct { Key key; size_t cell; } QEntry;

static inline bool key_lt(Key a, Key b) { return a.k1 < b.k1 || (a.k1 == b.k1 && a.k2 < b.k2); }

static inline Key calc_key(size_t u, size_t s_start, uint32_t km, const uint32_t *restrict g,
                           const uint32_t *restrict rhs) {
  uint32_t m = u32_min(g[u], rhs[u]);
  uint32_t k1 = m >= INF ? INF : m + manhattan(s_start, u) + km;
  return (Key){k1, m};
}

static inline size_t q_push(QEntry *restrict heap, size_t hlen, QEntry e) {
  size_t i = hlen;
  heap[i] = e;
  while (i > 0) {
    size_t p = (i - 1) / 2;
    if (key_lt(heap[i].key, heap[p].key) ||
        (heap[i].key.k1 == heap[p].key.k1 && heap[i].key.k2 == heap[p].key.k2 &&
         heap[i].cell < heap[p].cell)) {
      QEntry tmp = heap[p]; heap[p] = heap[i]; heap[i] = tmp;
      i = p;
    } else {
      break;
    }
  }
  return hlen + 1;
}

static inline QEntry q_pop(QEntry *restrict heap, size_t *restrict hlen) {
  QEntry top = heap[0];
  size_t nl = --(*hlen);
  heap[0] = heap[nl];
  size_t i = 0;
  for (;;) {
    size_t l = i * 2 + 1, r = l + 1, sm = i;
    if (l < nl && (key_lt(heap[l].key, heap[sm].key) ||
                   (heap[l].key.k1 == heap[sm].key.k1 && heap[l].key.k2 == heap[sm].key.k2 &&
                    heap[l].cell < heap[sm].cell))) sm = l;
    if (r < nl && (key_lt(heap[r].key, heap[sm].key) ||
                   (heap[r].key.k1 == heap[sm].key.k1 && heap[r].key.k2 == heap[sm].key.k2 &&
                    heap[r].cell < heap[sm].cell))) sm = r;
    if (sm == i) break;
    QEntry tmp = heap[sm]; heap[sm] = heap[i]; heap[i] = tmp;
    i = sm;
  }
  return top;
}

static size_t update_vertex(size_t u, size_t s_start, size_t s_goal, uint32_t km,
                            const uint8_t *restrict occ, const uint32_t *restrict g,
                            uint32_t *restrict rhs, QEntry *restrict heap, size_t hlen) {
  if (u != s_goal) {
    uint32_t best = INF;
    if (occ[u] == 0) {
      int64_t ux = (int64_t)(u % GRID_W), uy = (int64_t)(u / GRID_W);
      static const int64_t dxs[4] = {1, -1, 0, 0}, dys[4] = {0, 0, 1, -1};
      for (size_t d = 0; d < 4; d++) {
        int64_t nx = ux + dxs[d], ny = uy + dys[d];
        if (nx >= 0 && nx < GRID_W && ny >= 0 && ny < GRID_H) {
          size_t v = (size_t)ny * GRID_W + (size_t)nx;
          if (occ[v] == 0 && g[v] < INF) best = u32_min(best, g[v] + 1U);
        }
      }
    }
    rhs[u] = best;
  }
  if (g[u] != rhs[u] && hlen < CELLS * 8)
    return q_push(heap, hlen, (QEntry){calc_key(u, s_start, km, g, rhs), u});
  return hlen;
}

static size_t compute_shortest_path(size_t s_start, size_t s_goal, uint32_t km,
                                    const uint8_t *restrict occ, uint32_t *restrict g,
                                    uint32_t *restrict rhs, QEntry *restrict heap, size_t hlen,
                                    uint64_t *restrict exp_out) {
  uint64_t expanded = 0;
  static const int64_t dxs[4] = {1, -1, 0, 0}, dys[4] = {0, 0, 1, -1};
  for (size_t it = 0; it < CELLS * 8 && hlen > 0; it++) {
    Key sk = calc_key(s_start, s_start, km, g, rhs);
    if (!key_lt(heap[0].key, sk) && rhs[s_start] == g[s_start]) break;
    QEntry e = q_pop(heap, &hlen);
    size_t u = e.cell;
    if (g[u] == rhs[u]) continue;
    Key k_new = calc_key(u, s_start, km, g, rhs);
    if (key_lt(e.key, k_new)) {
      if (hlen < CELLS * 8) hlen = q_push(heap, hlen, (QEntry){k_new, u});
      continue;
    }
    expanded++;
    int64_t ux = (int64_t)(u % GRID_W), uy = (int64_t)(u / GRID_W);
    if (g[u] > rhs[u]) {
      g[u] = rhs[u];
      for (size_t d = 0; d < 4; d++) {
        int64_t nx = ux + dxs[d], ny = uy + dys[d];
        if (nx >= 0 && nx < GRID_W && ny >= 0 && ny < GRID_H)
          hlen = update_vertex((size_t)ny * GRID_W + (size_t)nx, s_start, s_goal, km, occ, g, rhs, heap, hlen);
      }
    } else {
      g[u] = INF;
      hlen = update_vertex(u, s_start, s_goal, km, occ, g, rhs, heap, hlen);
      for (size_t d = 0; d < 4; d++) {
        int64_t nx = ux + dxs[d], ny = uy + dys[d];
        if (nx >= 0 && nx < GRID_W && ny >= 0 && ny < GRID_H)
          hlen = update_vertex((size_t)ny * GRID_W + (size_t)nx, s_start, s_goal, km, occ, g, rhs, heap, hlen);
      }
    }
  }
  *exp_out = expanded;
  return hlen;
}

static void run_dstar_scenario(uint64_t seed, uint8_t *restrict occ, uint32_t *restrict g,
                               uint32_t *restrict rhs, QEntry *restrict heap,
                               uint64_t *restrict steps_out, uint64_t *restrict exp_out) {
  memset(occ, 0, CELLS);
  for (size_t i = 0; i < CELLS; i++) { g[i] = INF; rhs[i] = INF; }
  uint64_t rng = seed;
  for (size_t k = 0; k < 16; k++) {
    rng = splitmix64(rng); size_t x0 = 6 + ((size_t)rng % 48);
    rng = splitmix64(rng); size_t y0 = 6 + ((size_t)rng % 48);
    for (size_t y = y0; y < y0 + 5; y++)
      for (size_t x = x0; x < x0 + 5; x++) occ[y * GRID_W + x] = 1;
  }
  size_t s_cur = 2 * GRID_W + 2, s_last = s_cur, s_goal = 61 * GRID_W + 61;
  uint32_t km = 0;
  rhs[s_goal] = 0;
  size_t hlen = q_push(heap, 0, (QEntry){calc_key(s_goal, s_cur, km, g, rhs), s_goal});
  uint64_t total_exp = 0, exp0 = 0;
  hlen = compute_shortest_path(s_cur, s_goal, km, occ, g, rhs, heap, hlen, &exp0);
  total_exp += exp0;
  uint64_t steps_taken = 0;
  static const int64_t dxs[4] = {1, -1, 0, 0}, dys[4] = {0, 0, 1, -1};
  for (size_t step = 0; step < 240; step++) {
    if (s_cur == s_goal || g[s_cur] >= INF) break;
    int64_t ux = (int64_t)(s_cur % GRID_W), uy = (int64_t)(s_cur / GRID_W);
    size_t best_v = s_cur;
    uint32_t best_g = INF;
    for (size_t d = 0; d < 4; d++) {
      int64_t nx = ux + dxs[d], ny = uy + dys[d];
      if (nx >= 0 && nx < GRID_W && ny >= 0 && ny < GRID_H) {
        size_t v = (size_t)ny * GRID_W + (size_t)nx;
        if (occ[v] == 0 && g[v] < best_g) { best_g = g[v]; best_v = v; }
      }
    }
    if (best_v == s_cur) break;
    s_cur = best_v;
    steps_taken++;
    if ((step % 16) == 12) {
      size_t bx = (s_cur % GRID_W) + 2, by = (s_cur / GRID_W) + 2;
      if (bx < 59 && by < 59) {
        km += manhattan(s_last, s_cur);
        s_last = s_cur;
        for (size_t dy = 0; dy < 3; dy++) {
          for (size_t dx = 0; dx < 3; dx++) {
            size_t ob = (by + dy) * GRID_W + (bx + dx);
            if (ob != s_cur && ob != s_goal && occ[ob] == 0) {
              occ[ob] = 1;
              hlen = update_vertex(ob, s_cur, s_goal, km, occ, g, rhs, heap, hlen);
              int64_t ox = (int64_t)(ob % GRID_W), oy = (int64_t)(ob / GRID_W);
              for (size_t d = 0; d < 4; d++) {
                int64_t nx = ox + dxs[d], ny = oy + dys[d];
                if (nx >= 0 && nx < GRID_W && ny >= 0 && ny < GRID_H)
                  hlen = update_vertex((size_t)ny * GRID_W + (size_t)nx, s_cur, s_goal, km, occ, g, rhs, heap, hlen);
              }
            }
          }
        }
        uint64_t exp1 = 0;
        hlen = compute_shortest_path(s_cur, s_goal, km, occ, g, rhs, heap, hlen, &exp1);
        total_exp += exp1;
      }
    }
  }
  *steps_out = steps_taken;
  *exp_out = total_exp;
}

static uint64_t run_dstar_bench(size_t trials) {
  uint8_t *restrict occ = (uint8_t *)malloc(CELLS);
  uint32_t *restrict g = (uint32_t *)malloc(CELLS * sizeof(uint32_t));
  uint32_t *restrict rhs = (uint32_t *)malloc(CELLS * sizeof(uint32_t));
  QEntry *restrict heap = (QEntry *)malloc(CELLS * 8 * sizeof(QEntry));
  uint64_t h = FNV_OFFSET;
  for (size_t t = 0; t < trials; t++) {
    uint64_t st = 0, ex = 0;
    run_dstar_scenario(0x9290d57a00000029ULL + (uint64_t)t * 0x9e3779b97f4a7c15ULL, occ, g, rhs, heap, &st, &ex);
    h = fnv_u64(h, (st << 32) ^ ex);
  }
  free(occ); free(g); free(rhs); free(heap);
  return h;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t checksum = run_dstar_bench(32);
  uint64_t t1 = clock_ns();
  printf("RESULT b0466_dstar_lite_replan checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
