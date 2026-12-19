#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { W = 128, H = 128, CELLS = 16384, HEAP_CAP = 65536, INF_G = 0x3fffffff, QUERIES = 640 };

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

static inline uint32_t manhattan(size_t a, size_t b) {
  size_t ax = a % W, ay = a / W, bx = b % W, by = b / W;
  size_t dx = ax >= bx ? ax - bx : bx - ax;
  size_t dy = ay >= by ? ay - by : by - ay;
  return (uint32_t)(dx + dy);
}

static size_t heap_push(uint32_t *restrict hf, uint32_t *restrict hc,
                        size_t h_len, uint32_t f, uint32_t cell) {
  size_t pos = h_len;
  hf[pos] = f;
  hc[pos] = cell;
  while (pos > 0) {
    size_t parent = (pos - 1) / 2;
    if (hf[parent] <= hf[pos]) return h_len + 1;
    uint32_t tf = hf[parent], tc = hc[parent];
    hf[parent] = hf[pos];
    hc[parent] = hc[pos];
    hf[pos] = tf;
    hc[pos] = tc;
    pos = parent;
  }
  return h_len + 1;
}

static size_t heap_pop(uint32_t *restrict hf, uint32_t *restrict hc, size_t h_len) {
  size_t new_len = h_len - 1;
  if (new_len == 0) return 0;
  hf[0] = hf[new_len];
  hc[0] = hc[new_len];
  size_t pos = 0;
  while (pos < new_len) {
    size_t left = pos * 2 + 1;
    if (left >= new_len) return new_len;
    size_t right = left + 1;
    size_t best = (right < new_len && hf[right] < hf[left]) ? right : left;
    if (hf[pos] <= hf[best]) return new_len;
    uint32_t tf = hf[pos], tc = hc[pos];
    hf[pos] = hf[best];
    hc[pos] = hc[best];
    hf[best] = tf;
    hc[best] = tc;
    pos = best;
  }
  return new_len;
}

static inline size_t try_relax(const uint8_t *restrict grid, size_t nb,
                               uint32_t ng, size_t goal,
                               uint32_t *restrict gcost,
                               uint32_t *restrict hf, uint32_t *restrict hc,
                               size_t h_len) {
  if (grid[nb] == 0 && ng < gcost[nb]) {
    gcost[nb] = ng;
    if (h_len < HEAP_CAP) {
      return heap_push(hf, hc, h_len, ng + manhattan(nb, goal), (uint32_t)nb);
    }
  }
  return h_len;
}

static uint64_t astar_search(const uint8_t *restrict grid, size_t start, size_t goal,
                             uint32_t *restrict gcost, uint32_t *restrict hf,
                             uint32_t *restrict hc) {
  for (size_t i = 0; i < CELLS; i++) gcost[i] = INF_G;
  gcost[start] = 0;
  size_t h_len = heap_push(hf, hc, 0, manhattan(start, goal), (uint32_t)start);
  uint64_t expanded = 0;
  for (size_t steps = 0; h_len > 0 && steps < HEAP_CAP; steps++) {
    size_t u = (size_t)hc[0];
    uint32_t f_top = hf[0];
    h_len = heap_pop(hf, hc, h_len);
    if (u == goal) return ((uint64_t)gcost[goal] << 32) ^ expanded;
    uint32_t gu = gcost[u];
    if (f_top <= gu + manhattan(u, goal)) {
      expanded++;
      size_t x = u % W, y = u / W;
      uint32_t ng = gu + 1;
      if (x > 0) h_len = try_relax(grid, u - 1, ng, goal, gcost, hf, hc, h_len);
      if (x + 1 < W) h_len = try_relax(grid, u + 1, ng, goal, gcost, hf, hc, h_len);
      if (y > 0) h_len = try_relax(grid, u - W, ng, goal, gcost, hf, hc, h_len);
      if (y + 1 < H) h_len = try_relax(grid, u + W, ng, goal, gcost, hf, hc, h_len);
    }
  }
  return ((uint64_t)gcost[goal] << 32) ^ expanded;
}

int main(void) {
  uint8_t grid[CELLS];
  uint64_t rng = 0x18c0ffee00112233ULL;
  for (size_t y = 0; y < H; y++) {
    for (size_t x = 0; x < W; x++) {
      rng = splitmix64(rng);
      grid[y * W + x] = ((x % 8) != 0 && (y % 8) != 0 && (rng & 3ULL) == 0ULL) ? 1 : 0;
    }
  }
  uint32_t *gcost = (uint32_t *)calloc(CELLS, sizeof(uint32_t));
  uint32_t *hf = (uint32_t *)calloc(HEAP_CAP, sizeof(uint32_t));
  uint32_t *hc = (uint32_t *)calloc(HEAP_CAP, sizeof(uint32_t));
  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t q = 0; q < QUERIES; q++) {
    size_t sx = ((q * 11) % 16) * 8;
    size_t sy = ((q * 7 + 3) % 16) * 8;
    size_t gx = ((q * 13 + 9) % 16) * 8;
    size_t gy = ((q * 5 + 11) % 16) * 8;
    uint64_t res = astar_search(grid, sy * W + sx, gy * W + gx, gcost, hf, hc);
    h = (h ^ res) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT d18_grid_astar_naive checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(gcost);
  free(hf);
  free(hc);
  return 0;
}
