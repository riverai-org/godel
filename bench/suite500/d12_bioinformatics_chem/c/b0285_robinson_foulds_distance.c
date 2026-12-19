#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_TAXA = 128, N_NODES = 255, N_INTERNAL = 126, N_TREES = 64 };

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

typedef struct {
  uint64_t lo, hi;
} Split128;

static inline Split128 canonical(Split128 s) {
  return (s.lo & 1ULL) ? (Split128){~s.lo, ~s.hi} : s;
}

static inline int split_lt(Split128 a, Split128 b) {
  return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo);
}

typedef struct {
  uint16_t left, right;
} TreeEdge;

static void build_tree(const uint16_t *restrict base_order, size_t n_swaps, uint64_t seed,
                       TreeEdge *restrict nodes) {
  uint16_t active[N_TAXA];
  memcpy(active, base_order, N_TAXA * sizeof(uint16_t));
  uint64_t rng = seed;
  for (size_t sw = 0; sw < n_swaps; sw++) {
    rng = splitmix64(rng);
    size_t pos = (size_t)(rng % (uint64_t)(N_TAXA - 1));
    uint16_t tmp = active[pos];
    active[pos] = active[pos + 1];
    active[pos + 1] = tmp;
  }
  for (size_t i = 0; i < N_TAXA; i++) nodes[i] = (TreeEdge){0, 0};
  size_t rem = N_TAXA, nlen = N_TAXA;
  for (size_t step = 0; step < N_TAXA - 1; step++) {
    rng = splitmix64(rng);
    size_t idx = (size_t)(rng % (uint64_t)(rem - 1));
    uint16_t nid = (uint16_t)nlen;
    nodes[nlen++] = (TreeEdge){active[idx], active[idx + 1]};
    active[idx] = nid;
    for (size_t k = idx + 1; k < rem - 1; k++) active[k] = active[k + 1];
    rem--;
  }
}

static void extract_sorted_splits(const TreeEdge *restrict nodes, Split128 *restrict buf,
                                  Split128 *restrict out) {
  for (size_t l = 0; l < N_TAXA; l++) {
    if (l < 64) buf[l] = (Split128){1ULL << l, 0ULL};
    else buf[l] = (Split128){0ULL, 1ULL << (l - 64)};
  }
  for (size_t u = N_TAXA; u < N_NODES; u++) {
    Split128 bl = buf[nodes[u].left], br = buf[nodes[u].right];
    buf[u] = (Split128){bl.lo | br.lo, bl.hi | br.hi};
  }
  for (size_t idx = 0; idx < N_INTERNAL; idx++) out[idx] = canonical(buf[N_TAXA + idx]);
  for (size_t i = 1; i < N_INTERNAL; i++) {
    Split128 key = out[i];
    size_t j = i;
    while (j > 0 && split_lt(key, out[j - 1])) {
      out[j] = out[j - 1];
      j--;
    }
    out[j] = key;
  }
}

static inline size_t rf_distance_sorted(const Split128 *restrict a, const Split128 *restrict b) {
  size_t i = 0, j = 0, shared = 0;
  while (i < N_INTERNAL && j < N_INTERNAL) {
    if (a[i].hi == b[j].hi && a[i].lo == b[j].lo) { shared++; i++; j++; }
    else if (split_lt(a[i], b[j])) i++;
    else j++;
  }
  return 2 * N_INTERNAL - 2 * shared;
}

int main(void) {
  uint16_t base_order[N_TAXA];
  for (size_t i = 0; i < N_TAXA; i++) base_order[i] = (uint16_t)i;
  TreeEdge trees[N_TREES][N_NODES];
  for (size_t t = 0; t < N_TREES; t++) {
    size_t swaps = 4 + (t % 20) * 3;
    build_tree(base_order, swaps, 0x0583a000ULL + (uint64_t)t * 0x9e3779b9ULL, trees[t]);
  }
  Split128 buf[N_NODES];
  Split128 *all_splits = (Split128 *)malloc(N_TREES * N_INTERNAL * sizeof(Split128));

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t rep = 0; rep < 24; rep++) {
    for (size_t t = 0; t < N_TREES; t++) {
      extract_sorted_splits(trees[t], buf, all_splits + t * N_INTERNAL);
    }
    uint64_t dist_sum = 0;
    for (size_t i = 0; i < N_TREES; i++) {
      const Split128 *si = all_splits + i * N_INTERNAL;
      for (size_t j = i + 1; j < N_TREES; j++) {
        size_t rf = rf_distance_sorted(si, all_splits + j * N_INTERNAL);
        dist_sum += rf;
        checksum = (checksum ^ (uint64_t)rf) * 0x100000001b3ULL;
      }
    }
    uint64_t split_xor = dist_sum;
    for (size_t k = 0; k < N_TREES * N_INTERNAL; k++) split_xor ^= all_splits[k].lo ^ all_splits[k].hi;
    checksum = (checksum ^ split_xor) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0285_robinson_foulds_distance checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(all_splits);
  return 0;
}
