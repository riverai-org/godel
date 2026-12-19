#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum {
  ROUNDS = 120,
  NODES_LEN = 40960,
  EDGES_LEN = 65536,
  OUT_IR_LEN = 65536
};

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

static uint64_t *build_nodes(uint64_t seed, const uint64_t *restrict prev_ir) {
  uint64_t *nodes = (uint64_t *)malloc(NODES_LEN * sizeof(uint64_t));
  if (!nodes) abort();
  for (size_t i = 0; i < NODES_LEN; i++) {
    uint64_t pv = prev_ir[i];
    nodes[i] = (pv ^ seed ^ ((uint64_t)i * 0x517cc1b727220a95ULL)) * 0x94d049bb133111ebULL +
               (uint64_t)i;
  }
  return nodes;
}

static uint32_t *build_edges(uint64_t seed, const uint64_t *restrict nodes) {
  uint32_t *edges = (uint32_t *)malloc(EDGES_LEN * sizeof(uint32_t));
  if (!edges) abort();
  for (size_t i = 0; i < EDGES_LEN; i++) {
    size_t src = i % NODES_LEN;
    uint64_t h = (nodes[src] ^ seed ^ (uint64_t)i) * 0xbf58476d1ce4e5b9ULL;
    edges[i] = (uint32_t)((h >> 17) % NODES_LEN);
  }
  return edges;
}

static uint64_t *lower_ir_pass(const uint64_t *restrict nodes, const uint32_t *restrict edges,
                               const uint64_t *restrict prev_ir, uint64_t round) {
  uint64_t *out_ir = (uint64_t *)malloc(OUT_IR_LEN * sizeof(uint64_t));
  if (!out_ir) abort();
  for (size_t i = 0; i < OUT_IR_LEN; i++) {
    size_t dst = edges[i];
    uint64_t nv = nodes[dst];
    uint64_t pv = prev_ir[i];
    out_ir[i] = (nv ^ (pv >> 5) ^ (round * 0x9e3779b97f4a7c15ULL)) + (uint64_t)dst * 31ULL;
  }
  return out_ir;
}

int main(void) {
  uint64_t *prev_ir = (uint64_t *)malloc(OUT_IR_LEN * sizeof(uint64_t));
  if (!prev_ir) abort();
  uint64_t rng = 0x42c011a512345678ULL;
  for (size_t i = 0; i < OUT_IR_LEN; i++) {
    rng = splitmix64(rng ^ (uint64_t)i);
    prev_ir[i] = rng;
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    uint64_t seed = splitmix64(h ^ (uint64_t)r);
    uint64_t *nodes = build_nodes(seed, prev_ir);
    uint32_t *edges = build_edges(seed ^ 0xfeedfacecafebeefULL, nodes);
    uint64_t *out_ir = lower_ir_pass(nodes, edges, prev_ir, (uint64_t)r);
    uint64_t sum_v = 0, xor_v = 0;
    for (size_t i = 0; i < OUT_IR_LEN; i++) {
      uint64_t x = out_ir[i];
      sum_v += x;
      xor_v ^= (x >> 11);
    }
    h = (h ^ sum_v ^ (xor_v << 13)) * 0x100000001b3ULL;
    free(nodes);
    free(edges);
    free(prev_ir);
    prev_ir = out_ir;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT d42_compiler_pass_arena_1m checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(prev_ir);
  return 0;
}
