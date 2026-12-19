#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { GRID_W = 160, GRID_H = 160, CELLS = 25600 };
static const uint32_t NONE_CELL = 0xffffffffU;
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

static inline double rand_u01(uint64_t rng) {
  return (double)(int64_t)((rng >> 11) & 1048575ULL) * 0.00000095367431640625;
}

static void fill_dem(double *restrict dem, size_t w, size_t h, double phase, uint64_t seed) {
  uint64_t rng = seed;
  for (size_t y = 0; y < h; y++) {
    double fy = (double)(int64_t)y * 0.055;
    size_t row = y * w;
    for (size_t x = 0; x < w; x++) {
      double fx = (double)(int64_t)x * 0.055;
      rng = splitmix64(rng);
      double ridge = 120.0 * sin(fx + phase) * cos(fy - 0.5 * phase);
      double dome = 65.0 * sin((fx + fy) * 0.7 + phase) + 35.0 * cos((fx - fy) * 1.3);
      double slope = 0.25 * (double)(int64_t)(x + y);
      double micro = rand_u01(rng) * 0.15;
      dem[row + x] = 300.0 + ridge + dome + slope + micro;
    }
  }
}

static void compute_d8(const double *restrict dem, size_t w, size_t h,
                       uint32_t *restrict flow_to, uint32_t *restrict indeg) {
  size_t n = w * h;
  for (size_t i = 0; i < n; i++) {
    flow_to[i] = NONE_CELL;
    indeg[i] = 0U;
  }
  static const int64_t dx[8] = {1, 1, 0, -1, -1, -1, 0, 1};
  static const int64_t dy[8] = {0, 1, 1, 1, 0, -1, -1, -1};
  static const double inv_d[8] = {1.0, 0.7071067811865475, 1.0, 0.7071067811865475,
                                  1.0, 0.7071067811865475, 1.0, 0.7071067811865475};
  for (size_t y = 0; y < h; y++) {
    for (size_t x = 0; x < w; x++) {
      size_t idx = y * w + x;
      double z0 = dem[idx];
      double best_slope = 0.0;
      uint32_t best_nb = NONE_CELL;
      for (size_t d = 0; d < 8; d++) {
        int64_t nx = (int64_t)x + dx[d];
        int64_t ny = (int64_t)y + dy[d];
        if (nx >= 0 && nx < (int64_t)w && ny >= 0 && ny < (int64_t)h) {
          size_t nidx = (size_t)ny * w + (size_t)nx;
          double slope = (z0 - dem[nidx]) * inv_d[d];
          if (slope > best_slope) {
            best_slope = slope;
            best_nb = (uint32_t)nidx;
          }
        }
      }
      flow_to[idx] = best_nb;
      if (best_nb != NONE_CELL) indeg[best_nb]++;
    }
  }
}

static void accumulate_and_label(const uint32_t *restrict flow_to, uint32_t *restrict indeg,
                                 uint32_t *restrict accum, uint32_t *restrict basin,
                                 uint32_t *restrict queue, size_t n, uint64_t *restrict st_out,
                                 uint64_t *restrict ma_out, uint64_t *restrict bh_out) {
  size_t q_tail = 0;
  for (size_t i = 0; i < n; i++) {
    accum[i] = 1U;
    basin[i] = 0U;
    if (indeg[i] == 0U) queue[q_tail++] = (uint32_t)i;
  }
  for (size_t q_head = 0; q_head < q_tail; q_head++) {
    size_t u = (size_t)queue[q_head];
    uint32_t nxt = flow_to[u];
    if (nxt != NONE_CELL) {
      size_t v = (size_t)nxt;
      accum[v] += accum[u];
      if (indeg[v] > 0U && --indeg[v] == 0U) queue[q_tail++] = nxt;
    }
  }
  uint32_t next_basin = 1U;
  for (size_t i = 0; i < n; i++) {
    if (flow_to[i] == NONE_CELL) basin[i] = next_basin++;
  }
  for (size_t step = 0; step < q_tail; step++) {
    size_t u = (size_t)queue[q_tail - 1 - step];
    uint32_t nxt = flow_to[u];
    if (nxt != NONE_CELL) basin[u] = basin[nxt];
  }
  uint64_t streams = 0, max_acc = 0, b_hash = FNV_OFFSET;
  for (size_t i = 0; i < n; i++) {
    if (accum[i] >= 64U) streams++;
    if (accum[i] > max_acc) max_acc = accum[i];
    b_hash = fnv_u64(b_hash, (((uint64_t)basin[i]) << 20) ^ (uint64_t)accum[i]);
  }
  *st_out = streams;
  *ma_out = max_acc;
  *bh_out = b_hash;
}

static uint64_t run_dem_bench(size_t rounds) {
  double *restrict dem = (double *)malloc(CELLS * sizeof(double));
  uint32_t *restrict flow_to = (uint32_t *)malloc(CELLS * sizeof(uint32_t));
  uint32_t *restrict indeg = (uint32_t *)malloc(CELLS * sizeof(uint32_t));
  uint32_t *restrict accum = (uint32_t *)malloc(CELLS * sizeof(uint32_t));
  uint32_t *restrict basin = (uint32_t *)malloc(CELLS * sizeof(uint32_t));
  uint32_t *restrict queue = (uint32_t *)malloc(CELLS * sizeof(uint32_t));
  uint64_t h = FNV_OFFSET;
  for (size_t r = 0; r < rounds; r++) {
    double phase = (double)(int64_t)r * 0.41;
    fill_dem(dem, GRID_W, GRID_H, phase, 0x9160de8000000016ULL + (uint64_t)r * 0x9e3779b97f4a7c15ULL);
    compute_d8(dem, GRID_W, GRID_H, flow_to, indeg);
    uint64_t streams = 0, max_acc = 0, bh = 0;
    accumulate_and_label(flow_to, indeg, accum, basin, queue, CELLS, &streams, &max_acc, &bh);
    h = fnv_u64(h, streams ^ (max_acc << 16));
    h = fnv_u64(h, bh);
  }
  free(dem); free(flow_to); free(indeg); free(accum); free(basin); free(queue);
  return h;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t checksum = run_dem_bench(16);
  uint64_t t1 = clock_ns();
  printf("RESULT b0458_dem_d8_watershed checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
