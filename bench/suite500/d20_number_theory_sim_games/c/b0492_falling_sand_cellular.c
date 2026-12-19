#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 20 (`b0492_falling_sand_cellular`): Cellular falling-sand
   physics automaton simulating 7 interacting materials (empty, stone, sand,
   water, oil, fire, steam, acid) with density displacement and reactions. */

enum {
  W = 192,
  H = 192,
  STEPS = 240,
  EMPTY = 0,
  STONE = 1,
  SAND = 2,
  WATER = 3,
  OIL = 4,
  FIRE = 5,
  STEAM = 6,
  ACID = 7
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

static inline uint8_t density(uint8_t mat) {
  static const uint8_t d[8] = {0, 9, 4, 3, 2, 1, 1, 3};
  return d[mat & 7U];
}

typedef struct {
  uint8_t mat[W * H];
  uint8_t life[W * H];
  uint16_t stamp[W * H];
  uint16_t tick;
  uint64_t rng;
  uint64_t reactions;
} SandGrid;

static inline bool next_bit(SandGrid *g) {
  g->rng = splitmix64(g->rng);
  return (g->rng & 1ULL) != 0ULL;
}

static inline void swap_cells(SandGrid *g, size_t a, size_t b) {
  uint8_t tm = g->mat[a]; g->mat[a] = g->mat[b]; g->mat[b] = tm;
  uint8_t tl = g->life[a]; g->life[a] = g->life[b]; g->life[b] = tl;
  g->stamp[a] = g->tick;
  g->stamp[b] = g->tick;
}

static void grid_init(SandGrid *restrict g) {
  memset(g, 0, sizeof(*g));
  g->rng = 0x980fa111465a4d01ULL;
  for (size_t x = 0; x < W; x++) {
    g->mat[(H - 1) * W + x] = STONE;
    g->mat[x] = STONE;
  }
  for (size_t y = 0; y < H; y++) {
    g->mat[y * W] = STONE;
    g->mat[y * W + (W - 1)] = STONE;
  }
  for (size_t x = 20; x < 88; x++) g->mat[(55 + (x - 20) / 4) * W + x] = STONE;
  for (size_t x = 104; x < 172; x++) g->mat[(55 + (172 - x) / 4) * W + x] = STONE;
  for (size_t x = 48; x < 144; x++) g->mat[130 * W + x] = STONE;
  for (size_t y = 112; y < 130; y++) {
    for (size_t x = 52; x < 140; x++) g->mat[y * W + x] = y < 120 ? OIL : WATER;
  }
}

static void update_sand(SandGrid *restrict g, size_t idx, size_t x, size_t y) {
  size_t below = (y + 1) * W + x;
  if (density(g->mat[below]) < 4) {
    swap_cells(g, idx, below);
    return;
  }
  bool dir_l = next_bit(g);
  size_t d1 = (y + 1) * W + (dir_l ? x - 1 : x + 1);
  size_t d2 = (y + 1) * W + (dir_l ? x + 1 : x - 1);
  if (density(g->mat[d1]) < 4) swap_cells(g, idx, d1);
  else if (density(g->mat[d2]) < 4) swap_cells(g, idx, d2);
}

static void update_fluid(SandGrid *restrict g, size_t idx, size_t x, size_t y, uint8_t my_mat) {
  uint8_t my_d = density(my_mat);
  size_t below = (y + 1) * W + x;
  if (my_mat == ACID && (g->mat[below] == SAND || g->mat[below] == STONE) && y + 1 < H - 1) {
    g->mat[below] = EMPTY;
    g->mat[idx] = EMPTY;
    g->reactions++;
    return;
  }
  if (density(g->mat[below]) < my_d) {
    swap_cells(g, idx, below);
    return;
  }
  bool dir_l = next_bit(g);
  size_t s1 = dir_l ? x - 1 : x + 1;
  size_t s2 = dir_l ? x + 1 : x - 1;
  if (density(g->mat[(y + 1) * W + s1]) < my_d) swap_cells(g, idx, (y + 1) * W + s1);
  else if (density(g->mat[(y + 1) * W + s2]) < my_d) swap_cells(g, idx, (y + 1) * W + s2);
  else if (g->mat[y * W + s1] == EMPTY) swap_cells(g, idx, y * W + s1);
  else if (g->mat[y * W + s2] == EMPTY) swap_cells(g, idx, y * W + s2);
}

static void update_gas_fire(SandGrid *restrict g, size_t idx, size_t x, size_t y, uint8_t my_mat) {
  if (g->life[idx] <= 1) {
    g->mat[idx] = EMPTY;
    return;
  }
  g->life[idx]--;
  if (my_mat == FIRE) {
    size_t nbs[4] = {idx - W, idx + W, idx - 1, idx + 1};
    for (int k = 0; k < 4; k++) {
      size_t nb = nbs[k];
      if (g->mat[nb] == OIL) {
        g->mat[nb] = FIRE;
        g->life[nb] = 28;
        g->stamp[nb] = g->tick;
        g->reactions++;
      } else if (g->mat[nb] == WATER) {
        g->mat[nb] = STEAM;
        g->life[nb] = 36;
        g->mat[idx] = STEAM;
        g->life[idx] = 24;
        g->stamp[nb] = g->tick;
        g->reactions++;
        return;
      }
    }
  }
  size_t above = (y - 1) * W + x;
  if (g->mat[above] == EMPTY) {
    swap_cells(g, idx, above);
  } else {
    size_t side = next_bit(g) ? x - 1 : x + 1;
    if (g->mat[(y - 1) * W + side] == EMPTY) swap_cells(g, idx, (y - 1) * W + side);
  }
}

static void grid_step(SandGrid *restrict g, size_t step_i) {
  g->tick++;
  if (step_i < 180) {
    for (size_t dx = 0; dx < 6; dx++) {
      g->mat[2 * W + 34 + dx] = SAND;
      g->mat[2 * W + 150 + dx] = WATER;
    }
    if ((step_i % 4) == 0) g->mat[2 * W + 94] = ACID;
    if (step_i == 90) {
      g->mat[111 * W + 96] = FIRE;
      g->life[111 * W + 96] = 40;
    }
  }
  bool ltr = (step_i & 1) == 0;
  for (size_t y = H - 2; y >= 1; y--) {
    for (size_t xi = 1; xi < W - 1; xi++) {
      size_t x = ltr ? xi : (W - 1 - xi);
      size_t idx = y * W + x;
      if (g->stamp[idx] == g->tick) continue;
      uint8_t m = g->mat[idx];
      if (m == SAND) update_sand(g, idx, x, y);
      else if (m == WATER || m == OIL || m == ACID) update_fluid(g, idx, x, y, m);
      else if (m == FIRE || m == STEAM) update_gas_fire(g, idx, x, y, m);
    }
  }
}

int main(void) {
  uint64_t t0 = clock_ns();
  SandGrid *grid = malloc(sizeof(SandGrid));
  grid_init(grid);
  for (size_t s = 0; s < STEPS; s++) grid_step(grid, s);

  uint64_t counts[8] = {0};
  for (size_t i = 0; i < W * H; i++) counts[grid->mat[i]]++;
  uint64_t checksum = FNV_OFFSET;
  for (int i = 0; i < 8; i++) checksum = fnv_mix(checksum, counts[i]);
  checksum = fnv_mix(checksum, grid->reactions);
  for (size_t i = 0; i < 256; i++) checksum = fnv_mix(checksum, grid->mat[i * 143]);

  free(grid);
  uint64_t t1 = clock_ns();
  printf("RESULT b0492_falling_sand_cellular checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
