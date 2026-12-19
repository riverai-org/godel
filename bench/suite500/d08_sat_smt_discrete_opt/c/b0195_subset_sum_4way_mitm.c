#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 08 (`b0195_subset_sum_4way_mitm`): Exact Subset-Sum solver using
   Schroeppel-Shamir 4-way meet-in-the-middle streaming min-heap (A+B) vs max-heap (C+D). */

enum {
  QN = 9,
  N = 36,
  QSZ = 512,
  INSTANCES = 2
};

static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

typedef struct {
  uint64_t sum;
  uint16_t mask;
} SubSum;

typedef struct {
  uint64_t sum;
  uint16_t i;
  uint16_t j;
} HeapPair;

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

static void build_sorted_quarter(const uint64_t *restrict nums, size_t off, SubSum *restrict out,
                                 SubSum *restrict tmp) {
  out[0] = (SubSum){0ULL, 0U};
  size_t len = 1;
  for (size_t k = 0; k < QN; k++) {
    uint64_t w = nums[off + k];
    uint16_t mbit = (uint16_t)(1U << k);
    size_t i = 0, j = 0, p = 0;
    while (i < len && j < len) {
      if (out[i].sum <= out[j].sum + w) tmp[p++] = out[i++];
      else {
        tmp[p++] = (SubSum){out[j].sum + w, (uint16_t)(out[j].mask | mbit)};
        j++;
      }
    }
    while (i < len) tmp[p++] = out[i++];
    while (j < len) {
      tmp[p++] = (SubSum){out[j].sum + w, (uint16_t)(out[j].mask | mbit)};
      j++;
    }
    len <<= 1;
    memcpy(out, tmp, len * sizeof(SubSum));
  }
}

static inline void min_sift_down(HeapPair *restrict h, size_t n, size_t i) {
  for (;;) {
    size_t l = (i << 1) + 1;
    if (l >= n) break;
    size_t best = l, r = l + 1;
    if (r < n && h[r].sum < h[l].sum) best = r;
    if (h[best].sum < h[i].sum) {
      HeapPair t = h[i];
      h[i] = h[best];
      h[best] = t;
      i = best;
    } else {
      break;
    }
  }
}

static inline void max_sift_down(HeapPair *restrict h, size_t n, size_t i) {
  for (;;) {
    size_t l = (i << 1) + 1;
    if (l >= n) break;
    size_t best = l, r = l + 1;
    if (r < n && h[r].sum > h[l].sum) best = r;
    if (h[best].sum > h[i].sum) {
      HeapPair t = h[i];
      h[i] = h[best];
      h[best] = t;
      i = best;
    } else {
      break;
    }
  }
}

static void schroeppel_shamir(const uint64_t *restrict nums, uint64_t target, SubSum *restrict qa,
                              SubSum *restrict qb, SubSum *restrict qc, SubSum *restrict qd,
                              SubSum *restrict tmp, HeapPair *restrict min_h,
                              HeapPair *restrict max_h, uint64_t *restrict out_diff,
                              uint64_t *restrict out_mask, uint64_t *restrict out_steps) {
  build_sorted_quarter(nums, 0, qa, tmp);
  build_sorted_quarter(nums, QN, qb, tmp);
  build_sorted_quarter(nums, 2 * QN, qc, tmp);
  build_sorted_quarter(nums, 3 * QN, qd, tmp);

  for (size_t i = 0; i < QSZ; i++) {
    min_h[i] = (HeapPair){qa[i].sum + qb[0].sum, (uint16_t)i, 0U};
    max_h[i] = (HeapPair){qc[i].sum + qd[QSZ - 1].sum, (uint16_t)i, (uint16_t)(QSZ - 1)};
  }
  for (size_t b = QSZ / 2; b > 0; b--) {
    min_sift_down(min_h, QSZ, b - 1);
    max_sift_down(max_h, QSZ, b - 1);
  }

  size_t n_min = QSZ, n_max = QSZ;
  uint64_t best_diff = ~0ULL, best_mask = 0ULL, steps = 0ULL;
  while (n_min > 0 && n_max > 0) {
    steps++;
    HeapPair lo = min_h[0], hi = max_h[0];
    uint64_t total = lo.sum + hi.sum;
    uint64_t diff = total >= target ? (total - target) : (target - total);
    if (diff < best_diff) {
      best_diff = diff;
      best_mask = (uint64_t)qa[lo.i].mask | ((uint64_t)qb[lo.j].mask << QN) |
                  ((uint64_t)qc[hi.i].mask << (2 * QN)) | ((uint64_t)qd[hi.j].mask << (3 * QN));
      if (diff == 0ULL) break;
    }
    if (total < target) {
      size_t nj = (size_t)lo.j + 1;
      if (nj < QSZ) {
        min_h[0] = (HeapPair){qa[lo.i].sum + qb[nj].sum, lo.i, (uint16_t)nj};
        min_sift_down(min_h, n_min, 0);
      } else {
        if (--n_min > 0) {
          min_h[0] = min_h[n_min];
          min_sift_down(min_h, n_min, 0);
        }
      }
    } else {
      if (hi.j > 0U) {
        size_t nj = (size_t)hi.j - 1;
        max_h[0] = (HeapPair){qc[hi.i].sum + qd[nj].sum, hi.i, (uint16_t)nj};
        max_sift_down(max_h, n_max, 0);
      } else {
        if (--n_max > 0) {
          max_h[0] = max_h[n_max];
          max_sift_down(max_h, n_max, 0);
        }
      }
    }
  }
  *out_diff = best_diff;
  *out_mask = best_mask;
  *out_steps = steps;
}

int main(void) {
  uint64_t *nums = (uint64_t *)calloc(N, sizeof(uint64_t));
  SubSum *qa = (SubSum *)calloc(QSZ, sizeof(SubSum));
  SubSum *qb = (SubSum *)calloc(QSZ, sizeof(SubSum));
  SubSum *qc = (SubSum *)calloc(QSZ, sizeof(SubSum));
  SubSum *qd = (SubSum *)calloc(QSZ, sizeof(SubSum));
  SubSum *tmp = (SubSum *)calloc(QSZ, sizeof(SubSum));
  HeapPair *min_h = (HeapPair *)calloc(QSZ, sizeof(HeapPair));
  HeapPair *max_h = (HeapPair *)calloc(QSZ, sizeof(HeapPair));

  uint64_t t0 = clock_ns();
  uint64_t checksum = FNV_OFFSET;
  for (size_t inst = 0; inst < INSTANCES; inst++) {
    uint64_t rng = splitmix64(0x3900beef12345678ULL + (uint64_t)inst * 0x9e3779b97f4a7c15ULL);
    for (size_t i = 0; i < N; i++) {
      rng = splitmix64(rng);
      nums[i] = 1ULL + (rng & 0x000000ffffffffffULL);
    }
    rng = splitmix64(rng);
    uint64_t planted = rng & ((1ULL << N) - 1ULL);
    uint64_t target = 0;
    for (size_t i = 0; i < N; i++) {
      if ((planted & (1ULL << i)) != 0ULL) target += nums[i];
    }
    if ((inst & 1U) == 1U) target += 13ULL;

    uint64_t diff = 0, mask = 0, steps = 0;
    schroeppel_shamir(nums, target, qa, qb, qc, qd, tmp, min_h, max_h, &diff, &mask, &steps);
    uint64_t check_sum = 0;
    for (size_t i = 0; i < N; i++) {
      if ((mask & (1ULL << i)) != 0ULL) check_sum += nums[i];
    }
    uint64_t cdiff = check_sum >= target ? (check_sum - target) : (target - check_sum);
    uint64_t ok = (cdiff == diff) ? 1ULL : 0ULL;
    checksum = fnv_mix(fnv_mix(fnv_mix(fnv_mix(checksum, diff), ok), mask), steps);
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0195_subset_sum_4way_mitm checksum=%llu ns=%llu\n", (unsigned long long)checksum,
         (unsigned long long)(t1 - t0));

  free(nums);
  free(qa);
  free(qb);
  free(qc);
  free(qd);
  free(tmp);
  free(min_h);
  free(max_h);
  return 0;
}
