#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 20 (`b0495_forest_fire_percolation`): Drossel-Schwabl
   self-organized critical Forest-Fire model (stochastic tree growth, lightning
   ignition, BFS cluster burn propagation) with log-binned fire-size histogram. */

enum { N = 192, CELLS = 36864, EPOCHS = 2000, TREES_PER_EPOCH = 512 };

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

static inline size_t log2_bin(uint64_t v) {
  size_t b = 0;
  while (v > 1ULL && b < 15) {
    v >>= 1;
    b++;
  }
  return b;
}

static uint64_t burn_cluster(uint8_t *restrict tree, uint32_t *restrict queue, size_t start) {
  if (!tree[start]) return 0ULL;
  tree[start] = 0;
  queue[0] = (uint32_t)start;
  size_t head = 0, tail = 1;
  while (head < tail) {
    size_t cur = queue[head++];
    size_t r = cur / N, c = cur % N;
    if (r > 0 && tree[cur - N]) { tree[cur - N] = 0; queue[tail++] = (uint32_t)(cur - N); }
    if (r + 1 < N && tree[cur + N]) { tree[cur + N] = 0; queue[tail++] = (uint32_t)(cur + N); }
    if (c > 0 && tree[cur - 1]) { tree[cur - 1] = 0; queue[tail++] = (uint32_t)(cur - 1); }
    if (c + 1 < N && tree[cur + 1]) { tree[cur + 1] = 0; queue[tail++] = (uint32_t)(cur + 1); }
  }
  return (uint64_t)tail;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint8_t *tree = calloc(CELLS, 1);
  uint32_t *queue = malloc(CELLS * sizeof(uint32_t));
  uint64_t hist[16] = {0};
  uint64_t rng = 0x990f07e57f17e001ULL, total_burned = 0, max_fire = 0;

  for (size_t ep = 0; ep < EPOCHS; ep++) {
    for (size_t g = 0; g < TREES_PER_EPOCH; g++) {
      rng = splitmix64(rng);
      tree[rng % CELLS] = 1;
    }
    for (int bolt = 0; bolt < 2; bolt++) {
      rng = splitmix64(rng);
      uint64_t burned = burn_cluster(tree, queue, (size_t)(rng % CELLS));
      if (burned > 0ULL) {
        total_burned += burned;
        if (burned > max_fire) max_fire = burned;
        hist[log2_bin(burned)]++;
      }
    }
  }

  uint64_t standing = 0;
  for (size_t i = 0; i < CELLS; i++) standing += tree[i];
  uint64_t checksum = FNV_OFFSET;
  for (int i = 0; i < 16; i++) checksum = fnv_mix(checksum, hist[i]);
  checksum = fnv_mix(fnv_mix(fnv_mix(checksum, total_burned), max_fire), standing);

  free(tree);
  free(queue);
  uint64_t t1 = clock_ns();
  printf("RESULT b0495_forest_fire_percolation checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
