#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N_ROWS = 1048576, K = 128 };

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

typedef struct { uint64_t score; uint32_t row_id; } ScoredRow;

static inline bool heap_worse(ScoredRow a, ScoredRow b) {
  return a.score < b.score || (a.score == b.score && a.row_id > b.row_id);
}

static inline void sift_down(ScoredRow *restrict items, size_t i, size_t hlen) {
  for (;;) {
    size_t l = (i << 1) + 1;
    if (l >= hlen) break;
    size_t best = l, r = l + 1;
    if (r < hlen && heap_worse(items[r], items[l])) best = r;
    if (heap_worse(items[best], items[i])) {
      ScoredRow tmp = items[i]; items[i] = items[best]; items[best] = tmp; i = best;
    } else break;
  }
}

static inline void sift_up(ScoredRow *restrict items, size_t i) {
  while (i > 0) {
    size_t p = (i - 1) >> 1;
    if (heap_worse(items[i], items[p])) {
      ScoredRow tmp = items[p]; items[p] = items[i]; items[i] = tmp; i = p;
    } else break;
  }
}

int main(void) {
  uint64_t *scores = (uint64_t *)malloc(N_ROWS * sizeof(uint64_t));
  uint32_t *weights = (uint32_t *)malloc(N_ROWS * sizeof(uint32_t));

  uint64_t rng = 0x9170b0009170b001ULL;
  for (size_t i = 0; i < N_ROWS; i++) {
    rng = splitmix64(rng);
    scores[i] = rng & 0x0000ffffffffffffULL;
    weights[i] = (uint32_t)((rng >> 48) & 1023ULL);
  }

  ScoredRow items[K];
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 16; round++) {
    size_t hlen = 0;
    uint64_t mul = (uint64_t)round * 3ULL + 1ULL;
    for (size_t i = 0; i < N_ROWS; i++) {
      uint64_t s = scores[i] + (uint64_t)weights[i] * mul;
      if (hlen < K) {
        items[hlen] = (ScoredRow){s, (uint32_t)i};
        sift_up(items, hlen++);
      } else if (s >= items[0].score) {
        ScoredRow cand = {s, (uint32_t)i};
        if (heap_worse(items[0], cand)) { items[0] = cand; sift_down(items, 0, K); }
      }
    }
    for (size_t end = hlen; end > 1; end--) {
      ScoredRow tmp = items[0]; items[0] = items[end - 1]; items[end - 1] = tmp;
      sift_down(items, 0, end - 1);
    }
    uint64_t h = 0;
    for (size_t i = 0; i < hlen; i++) h = (h * 31ULL) ^ items[i].score ^ ((uint64_t)items[i].row_id << 17);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0048_topk_heap_scan checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(scores); free(weights);
  return 0;
}
