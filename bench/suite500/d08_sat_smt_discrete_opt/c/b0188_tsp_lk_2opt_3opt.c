#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 08 (`b0188_tsp_lk_2opt_3opt`): Large-instance Euclidean TSP (`N = 220`)
   Iterated Local Search with Nearest-Neighbor, 2-opt, Or-opt, and double-bridge kicks. */

enum {
  N = 220,
  ILS_KICKS = 10
};

static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t splitmix64(uint64_t z) {
  z += 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline int32_t isqrt_u64(uint64_t x) {
  uint64_t r = 0, bit = 1ULL << 30, n = x;
  while (bit > n) bit >>= 2;
  while (bit != 0ULL) {
    if (n >= r + bit) {
      n -= r + bit;
      r = (r >> 1) + bit;
    } else {
      r >>= 1;
    }
    bit >>= 2;
  }
  return (int32_t)r;
}

static void gen_tsp(uint64_t seed, int32_t *restrict cx, int32_t *restrict cy,
                    int32_t *restrict dist) {
  uint64_t rng = seed;
  for (size_t i = 0; i < N; i++) {
    rng = splitmix64(rng);
    cx[i] = (int32_t)(rng % 20000ULL);
    rng = splitmix64(rng);
    cy[i] = (int32_t)(rng % 20000ULL);
  }
  for (size_t i = 0; i < N; i++) {
    dist[i * N + i] = 0;
    for (size_t j = i + 1; j < N; j++) {
      int64_t dx = cx[i] - cx[j], dy = cy[i] - cy[j];
      int32_t d = isqrt_u64((uint64_t)(dx * dx + dy * dy));
      dist[i * N + j] = d;
      dist[j * N + i] = d;
    }
  }
}

static int32_t nearest_neighbor(const int32_t *restrict dist, size_t *restrict tour,
                                uint8_t *restrict used) {
  memset(used, 0, N);
  tour[0] = 0;
  used[0] = 1U;
  int32_t cost = 0;
  size_t cur = 0;
  for (size_t step = 1; step < N; step++) {
    size_t best_j = 0;
    int32_t best_d = 1000000000;
    const int32_t *restrict row = dist + cur * N;
    for (size_t j = 0; j < N; j++) {
      if (used[j] == 0U && row[j] < best_d) {
        best_d = row[j];
        best_j = j;
      }
    }
    tour[step] = best_j;
    used[best_j] = 1U;
    cost += best_d;
    cur = best_j;
  }
  return cost + dist[cur * N];
}

static inline void reverse_seg(size_t *restrict tour, size_t lo, size_t hi) {
  while (lo < hi) {
    size_t tmp = tour[lo];
    tour[lo++] = tour[hi];
    tour[hi--] = tmp;
  }
}

static int32_t local_2opt(const int32_t *restrict dist, size_t *restrict tour, int32_t cost) {
  for (size_t pass = 0; pass < 256; pass++) {
    bool improved = false;
    for (size_t i = 0; i < N - 2; i++) {
      size_t a = tour[i], b = tour[i + 1];
      int32_t dab = dist[a * N + b];
      size_t j_end = (i == 0) ? (N - 1) : N;
      for (size_t j = i + 2; j < j_end; j++) {
        size_t c = tour[j], d = tour[(j + 1) % N];
        int32_t gain = dab + dist[c * N + d] - (dist[a * N + c] + dist[b * N + d]);
        if (gain > 0) {
          reverse_seg(tour, i + 1, j);
          cost -= gain;
          improved = true;
          break;
        }
      }
    }
    if (!improved) break;
  }
  return cost;
}

static int32_t local_or_opt(const int32_t *restrict dist, size_t *restrict tour,
                            size_t *restrict tmp, int32_t cost) {
  for (size_t pass = 0; pass < 32; pass++) {
    bool improved = false;
    for (size_t seg_len = 1; seg_len <= 3; seg_len++) {
      for (size_t i = 1; i + seg_len < N; i++) {
        size_t prev_i = tour[i - 1], first_s = tour[i];
        size_t last_s = tour[i + seg_len - 1], next_i = tour[i + seg_len];
        int32_t rem_delta =
            dist[prev_i * N + next_i] - dist[prev_i * N + first_s] - dist[last_s * N + next_i];
        size_t best_pos = N;
        int32_t best_gain = 0;
        for (size_t p = 0; p < N - 1; p++) {
          if (p + 1 >= i && p <= i + seg_len) continue;
          size_t u = tour[p], v = tour[p + 1];
          int32_t ins_delta = dist[u * N + first_s] + dist[last_s * N + v] - dist[u * N + v];
          int32_t gain = -(rem_delta + ins_delta);
          if (gain > best_gain) {
            best_gain = gain;
            best_pos = p;
          }
        }
        if (best_pos < N) {
          size_t out = 0;
          for (size_t k = 0; k < N; k++) {
            if (k >= i && k < i + seg_len) continue;
            tmp[out++] = tour[k];
            if (k == best_pos) {
              for (size_t s = 0; s < seg_len; s++) tmp[out++] = tour[i + s];
            }
          }
          memcpy(tour, tmp, N * sizeof(size_t));
          cost -= best_gain;
          improved = true;
          break;
        }
      }
    }
    if (!improved) break;
  }
  return cost;
}

static int32_t double_bridge_kick(uint64_t *restrict io_rng, const size_t *restrict src,
                                  size_t *restrict dst, const int32_t *restrict dist) {
  uint64_t rng = splitmix64(*io_rng);
  size_t p1 = 10 + (size_t)(rng % 40ULL);
  rng = splitmix64(rng);
  size_t p2 = p1 + 15 + (size_t)(rng % 40ULL);
  rng = splitmix64(rng);
  size_t p3 = p2 + 15 + (size_t)(rng % 40ULL);
  *io_rng = rng;
  size_t out = 0;
  for (size_t i = 0; i < p1; i++) dst[out++] = src[i];
  for (size_t i = p3; i < N; i++) dst[out++] = src[i];
  for (size_t i = p2; i < p3; i++) dst[out++] = src[i];
  for (size_t i = p1; i < p2; i++) dst[out++] = src[i];
  int32_t c = 0;
  for (size_t i = 0; i < N; i++) c += dist[dst[i] * N + dst[(i + 1) % N]];
  return c;
}

int main(void) {
  int32_t *cx = (int32_t *)calloc(N, sizeof(int32_t));
  int32_t *cy = (int32_t *)calloc(N, sizeof(int32_t));
  int32_t *dist = (int32_t *)calloc(N * N, sizeof(int32_t));
  uint8_t *used = (uint8_t *)calloc(N, sizeof(uint8_t));
  size_t *tour = (size_t *)calloc(N, sizeof(size_t));
  size_t *best_tour = (size_t *)calloc(N, sizeof(size_t));
  size_t *tmp = (size_t *)calloc(N, sizeof(size_t));

  uint64_t t0 = clock_ns();
  gen_tsp(0x3730beefcafe0007ULL, cx, cy, dist);
  int32_t cur_cost = nearest_neighbor(dist, tour, used);
  cur_cost = local_2opt(dist, tour, cur_cost);
  cur_cost = local_or_opt(dist, tour, tmp, cur_cost);
  int32_t best_cost = cur_cost;
  memcpy(best_tour, tour, N * sizeof(size_t));

  uint64_t rng = 0x3730112233445566ULL;
  for (size_t kick = 0; kick < ILS_KICKS; kick++) {
    int32_t kcost = double_bridge_kick(&rng, best_tour, tour, dist);
    int32_t c = local_2opt(dist, tour, kcost);
    c = local_or_opt(dist, tour, tmp, c);
    c = local_2opt(dist, tour, c);
    if (c < best_cost) {
      best_cost = c;
      memcpy(best_tour, tour, N * sizeof(size_t));
    }
  }

  int32_t verify_cost = 0;
  uint64_t th = FNV_OFFSET;
  for (size_t i = 0; i < N; i++) {
    verify_cost += dist[best_tour[i] * N + best_tour[(i + 1) % N]];
    th = fnv_mix(th, best_tour[i]);
  }
  uint64_t ok = (verify_cost == best_cost) ? 1ULL : 0ULL;
  uint64_t checksum = fnv_mix(fnv_mix(fnv_mix(FNV_OFFSET, (uint64_t)best_cost), ok), th);
  uint64_t t1 = clock_ns();

  printf("RESULT b0188_tsp_lk_2opt_3opt checksum=%llu ns=%llu\n", (unsigned long long)checksum,
         (unsigned long long)(t1 - t0));

  free(cx);
  free(cy);
  free(dist);
  free(used);
  free(tour);
  free(best_tour);
  free(tmp);
  return 0;
}
