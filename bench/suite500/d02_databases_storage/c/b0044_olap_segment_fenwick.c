#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N = 65536, N_OPS = 131072 };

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
  uint64_t *bit, *seg_sum, *seg_max;
} OlapCube;

static void cube_build(OlapCube *restrict c, const uint64_t *restrict init_vals) {
  memset(c->bit, 0, (N + 1) * sizeof(uint64_t));
  for (size_t i = 0; i < N; i++) {
    uint64_t v = init_vals[i];
    c->seg_sum[N + i] = v;
    c->seg_max[N + i] = v;
    size_t idx = i + 1;
    c->bit[idx] += v;
    size_t parent = idx + (idx & (0 - idx));
    if (parent <= N) c->bit[parent] += c->bit[idx];
  }
  for (size_t i = N - 1; i > 0; i--) {
    c->seg_sum[i] = c->seg_sum[i << 1] + c->seg_sum[(i << 1) | 1];
    uint64_t a = c->seg_max[i << 1], b = c->seg_max[(i << 1) | 1];
    c->seg_max[i] = a >= b ? a : b;
  }
}

static inline void bit_add(uint64_t *restrict bit, size_t pos, uint64_t delta) {
  for (size_t i = pos + 1; i <= N; i += i & (0 - i)) bit[i] += delta;
}

static inline uint64_t bit_prefix(const uint64_t *restrict bit, size_t i) {
  uint64_t s = 0;
  for (; i > 0; i -= i & (0 - i)) s += bit[i];
  return s;
}

static inline void seg_add(OlapCube *restrict c, size_t pos, uint64_t delta) {
  size_t p = pos + N;
  uint64_t nv = c->seg_sum[p] + delta;
  c->seg_sum[p] = nv;
  c->seg_max[p] = nv;
  for (p >>= 1; p > 0; p >>= 1) {
    c->seg_sum[p] = c->seg_sum[p << 1] + c->seg_sum[(p << 1) | 1];
    uint64_t a = c->seg_max[p << 1], b = c->seg_max[(p << 1) | 1];
    c->seg_max[p] = a >= b ? a : b;
  }
}

static inline void seg_query(const OlapCube *restrict c, size_t l0, size_t r0,
                             uint64_t *restrict out_s, uint64_t *restrict out_m) {
  size_t l = l0 + N, r = r0 + N;
  uint64_t sum = 0, mx = 0;
  while (l < r) {
    if (l & 1) { sum += c->seg_sum[l]; if (c->seg_max[l] > mx) mx = c->seg_max[l]; l++; }
    if (r & 1) { --r; sum += c->seg_sum[r]; if (c->seg_max[r] > mx) mx = c->seg_max[r]; }
    l >>= 1; r >>= 1;
  }
  *out_s = sum;
  *out_m = mx;
}

int main(void) {
  uint64_t *init_vals = (uint64_t *)malloc(N * sizeof(uint64_t));
  uint8_t *op_kind = (uint8_t *)malloc(N_OPS);
  uint32_t *op_a = (uint32_t *)malloc(N_OPS * sizeof(uint32_t));
  uint32_t *op_b = (uint32_t *)malloc(N_OPS * sizeof(uint32_t));

  uint64_t rng = 0x80fe110080fe1101ULL;
  for (size_t i = 0; i < N; i++) { rng = splitmix64(rng); init_vals[i] = (rng & 0xffffULL) + 1ULL; }
  for (size_t i = 0; i < N_OPS; i++) {
    rng = splitmix64(rng);
    op_kind[i] = ((rng & 3ULL) == 0ULL) ? 0U : 1U;
    uint32_t x = (uint32_t)((rng >> 4) & (N - 1));
    uint32_t y = (uint32_t)((rng >> 20) & (N - 1));
    if (op_kind[i] == 0) {
      op_a[i] = x;
      op_b[i] = (uint32_t)(((rng >> 36) & 4095ULL) + 1ULL);
    } else {
      op_a[i] = x < y ? x : y;
      op_b[i] = (x < y ? y : x) + 1U;
    }
  }

  OlapCube cube = {
    .bit = (uint64_t *)malloc((N + 1) * sizeof(uint64_t)),
    .seg_sum = (uint64_t *)malloc(N * 2 * sizeof(uint64_t)),
    .seg_max = (uint64_t *)malloc(N * 2 * sizeof(uint64_t)),
  };

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 2; round++) {
    init_vals[round * 31] += 7ULL;
    cube_build(&cube, init_vals);
    uint64_t q_acc = 0;
    for (size_t i = 0; i < N_OPS; i++) {
      if (op_kind[i] == 0) {
        uint64_t d = (uint64_t)op_b[i] + (uint64_t)round;
        bit_add(cube.bit, op_a[i], d);
        seg_add(&cube, op_a[i], d);
      } else {
        uint64_t bit_s = bit_prefix(cube.bit, op_b[i]) - bit_prefix(cube.bit, op_a[i]);
        uint64_t seg_s = 0, seg_m = 0;
        seg_query(&cube, op_a[i], op_b[i], &seg_s, &seg_m);
        q_acc = (q_acc * 31ULL) ^ bit_s ^ seg_s ^ (seg_m << 11);
      }
    }
    checksum = (checksum ^ q_acc) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0044_olap_segment_fenwick checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(cube.bit); free(cube.seg_sum); free(cube.seg_max);
  free(init_vals); free(op_kind); free(op_a); free(op_b);
  return 0;
}
