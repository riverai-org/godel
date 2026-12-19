#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 20 (`b0496_hoshen_kopelman_perc`): Hoshen-Kopelman 2D and
   3D site percolation cluster labeling with path-compressed union-find across
   critical thresholds (`p_c ~ 0.5927` in 2D, `p_c ~ 0.3116` in 3D). */

enum { N2 = 256, N3 = 48, TRIALS_2D = 10, TRIALS_3D = 6 };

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

typedef struct {
  uint32_t *parent, *sz, *labels;
  uint32_t next_lbl;
} HkUf;

static inline uint32_t hk_find(HkUf *restrict hk, uint32_t x) {
  while (hk->parent[x] != x) {
    uint32_t gp = hk->parent[hk->parent[x]];
    hk->parent[x] = gp;
    x = gp;
  }
  return x;
}

static inline uint32_t hk_unite(HkUf *restrict hk, uint32_t a, uint32_t b) {
  uint32_t ra = hk_find(hk, a), rb = hk_find(hk, b);
  if (ra == rb) return ra;
  if (hk->sz[ra] < hk->sz[rb]) {
    hk->parent[ra] = rb;
    hk->sz[rb] += hk->sz[ra];
    return rb;
  }
  hk->parent[rb] = ra;
  hk->sz[ra] += hk->sz[rb];
  return ra;
}

static inline uint32_t hk_fresh(HkUf *restrict hk) {
  uint32_t id = hk->next_lbl++;
  hk->parent[id] = id;
  hk->sz[id] = 1U;
  return id;
}

static void run_2d(HkUf *restrict hk, uint64_t p_thresh, uint64_t rng, uint64_t *o_sp,
                   uint64_t *o_mx, uint64_t *o_s2) {
  hk->next_lbl = 1U;
  memset(hk->labels, 0, N2 * N2 * sizeof(uint32_t));
  for (size_t y = 0; y < N2; y++) {
    size_t row = y * N2;
    for (size_t x = 0; x < N2; x++) {
      rng = splitmix64(rng);
      if ((rng % 10000ULL) >= p_thresh) continue;
      uint32_t up = y > 0 ? hk->labels[(y - 1) * N2 + x] : 0U;
      uint32_t left = x > 0 ? hk->labels[row + x - 1] : 0U;
      if (!up && !left) hk->labels[row + x] = hk_fresh(hk);
      else if (up && !left) { uint32_t r = hk_find(hk, up); hk->labels[row + x] = r; hk->sz[r]++; }
      else if (!up && left) { uint32_t r = hk_find(hk, left); hk->labels[row + x] = r; hk->sz[r]++; }
      else { uint32_t r = hk_unite(hk, up, left); hk->labels[row + x] = r; hk->sz[r]++; }
    }
  }
  uint8_t *top_seen = calloc(hk->next_lbl, 1);
  for (size_t x = 0; x < N2; x++) {
    if (hk->labels[x]) top_seen[hk_find(hk, hk->labels[x])] = 1;
  }
  uint64_t spans = 0;
  size_t bot = (N2 - 1) * N2;
  for (size_t x = 0; x < N2; x++) {
    if (hk->labels[bot + x] && top_seen[hk_find(hk, hk->labels[bot + x])]) {
      spans = 1;
      break;
    }
  }
  free(top_seen);
  uint64_t mx = 0, s2 = 0;
  for (uint32_t id = 1; id < hk->next_lbl; id++) {
    if (hk->parent[id] == id) {
      uint64_t s = hk->sz[id];
      if (s > mx) mx = s;
      s2 += s * s;
    }
  }
  *o_sp = spans;
  *o_mx = mx;
  *o_s2 = s2;
}

static void run_3d(HkUf *restrict hk, uint64_t p_thresh, uint64_t rng, uint64_t *o_mx,
                   uint64_t *o_s2) {
  const size_t sl = N3 * N3;
  hk->next_lbl = 1U;
  memset(hk->labels, 0, N3 * sl * sizeof(uint32_t));
  for (size_t z = 0; z < N3; z++) {
    size_t zb = z * sl;
    for (size_t y = 0; y < N3; y++) {
      size_t yb = zb + y * N3;
      for (size_t x = 0; x < N3; x++) {
        rng = splitmix64(rng);
        if ((rng % 10000ULL) >= p_thresh) continue;
        uint32_t lz = z > 0 ? hk->labels[yb - sl + x] : 0U;
        uint32_t ly = y > 0 ? hk->labels[yb - N3 + x] : 0U;
        uint32_t lx = x > 0 ? hk->labels[yb + x - 1] : 0U;
        uint32_t r = 0U;
        if (lz) r = hk_find(hk, lz);
        if (ly) r = r == 0U ? hk_find(hk, ly) : hk_unite(hk, r, ly);
        if (lx) r = r == 0U ? hk_find(hk, lx) : hk_unite(hk, r, lx);
        if (!r) hk->labels[yb + x] = hk_fresh(hk);
        else { hk->labels[yb + x] = r; hk->sz[r]++; }
      }
    }
  }
  uint64_t mx = 0, s2 = 0;
  for (uint32_t id = 1; id < hk->next_lbl; id++) {
    if (hk->parent[id] == id) {
      uint64_t s = hk->sz[id];
      if (s > mx) mx = s;
      s2 += s * s;
    }
  }
  *o_mx = mx;
  *o_s2 = s2;
}

int main(void) {
  uint64_t t0 = clock_ns();
  const size_t max_c = N3 * N3 * N3;
  HkUf hk = {calloc(max_c + 1, 4), calloc(max_c + 1, 4), calloc(max_c, 4), 1};
  uint64_t checksum = FNV_OFFSET;
  static const uint64_t ps2[5] = {5600, 5800, 5927, 6050, 6200};
  static const uint64_t ps3[3] = {2950, 3116, 3300};

  for (size_t tr = 0; tr < TRIALS_2D; tr++) {
    uint64_t sp = 0, mx = 0, s2 = 0;
    run_2d(&hk, ps2[tr % 5], 0x9912d00001ULL + (uint64_t)tr * 0x9e3779b9ULL, &sp, &mx, &s2);
    checksum = fnv_mix(fnv_mix(fnv_mix(checksum, sp), mx), s2);
  }
  for (size_t tr = 0; tr < TRIALS_3D; tr++) {
    uint64_t mx = 0, s2 = 0;
    run_3d(&hk, ps3[tr % 3], 0x9913d00001ULL + (uint64_t)tr * 0xbf58476dULL, &mx, &s2);
    checksum = fnv_mix(fnv_mix(checksum, mx), s2);
  }

  free(hk.parent); free(hk.sz); free(hk.labels);
  uint64_t t1 = clock_ns();
  printf("RESULT b0496_hoshen_kopelman_perc checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
