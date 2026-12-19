#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 Domain 08 (`b0194_partition_kk_bnb`): Multi-way (`K = 3`) Karmarkar-Karp LDM
   heuristic and Complete Karmarkar-Karp (CKK) exact branch-and-bound number partitioning. */

enum {
  N_CKK = 24,
  N_KWAY = 16,
  INSTANCES = 10
};

static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

typedef struct {
  int64_t a, b, c;
} Tuple3;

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

static inline Tuple3 tuple3_norm(int64_t x, int64_t y, int64_t z) {
  if (x < y) { int64_t t = x; x = y; y = t; }
  if (y < z) { int64_t t = y; y = z; z = t; }
  if (x < y) { int64_t t = x; x = y; y = t; }
  return (Tuple3){x - z, y - z, 0};
}

static void sort_desc(int64_t *restrict arr, size_t n) {
  for (size_t i = 1; i < n; i++) {
    int64_t key = arr[i];
    size_t j = i;
    while (j > 0 && arr[j - 1] < key) {
      arr[j] = arr[j - 1];
      j--;
    }
    arr[j] = key;
  }
}

static int64_t ckk_2way(size_t depth, size_t len, int64_t rem_sum, int64_t best,
                        int64_t *restrict buf, uint64_t *restrict out_nodes) {
  const int64_t *restrict cur = buf + depth * N_CKK;
  if (len == 0) {
    *out_nodes = 1;
    return 0 < best ? 0 : best;
  }
  int64_t top = cur[0];
  if (len == 1) {
    *out_nodes = 1;
    return top < best ? top : best;
  }
  int64_t rest = rem_sum - top;
  if (top >= rest) {
    int64_t diff = top - rest;
    *out_nodes = 1;
    return diff < best ? diff : best;
  }
  if (best <= 1 && (rem_sum & 1LL) == best) {
    *out_nodes = 1;
    return best;
  }

  uint64_t nodes = 1;
  if (depth + 1 < N_CKK) {
    int64_t second = cur[1];
    int64_t *restrict nxt = buf + (depth + 1) * N_CKK;
    size_t nlen = len - 1;
    int64_t diff_v = top - second;
    size_t ins = 0;
    bool placed = false;
    for (size_t i = 2; i < len; i++) {
      int64_t x = cur[i];
      if (!placed && diff_v >= x) {
        nxt[ins++] = diff_v;
        placed = true;
      }
      nxt[ins++] = x;
    }
    if (!placed) nxt[ins] = diff_v;
    uint64_t n1 = 0;
    best = ckk_2way(depth + 1, nlen, rem_sum - 2 * second, best, buf, &n1);
    nodes += n1;
    if (best <= (rem_sum & 1LL)) {
      *out_nodes = nodes;
      return best;
    }
    nxt[0] = top + second;
    for (size_t i = 2; i < len; i++) nxt[i - 1] = cur[i];
    uint64_t n2 = 0;
    best = ckk_2way(depth + 1, nlen, rem_sum, best, buf, &n2);
    nodes += n2;
  }
  *out_nodes = nodes;
  return best;
}

static int64_t kway_kk_ldm(const int64_t *restrict nums, size_t n, Tuple3 *restrict tuples) {
  for (size_t i = 0; i < n; i++) tuples[i] = (Tuple3){nums[i], 0, 0};
  size_t len = n;
  while (len > 1) {
    Tuple3 t0 = tuples[0], t1 = tuples[1];
    Tuple3 merged = tuple3_norm(t0.a + t1.c, t0.b + t1.b, t0.c + t1.a);
    size_t pos = 0;
    bool inserted = false;
    for (size_t i = 2; i < len; i++) {
      if (!inserted && merged.a >= tuples[i].a) {
        tuples[pos++] = merged;
        inserted = true;
      }
      tuples[pos++] = tuples[i];
    }
    if (!inserted) tuples[pos] = merged;
    len--;
  }
  return tuples[0].a;
}

static int64_t bnb_3way(size_t idx, size_t n, int64_t s0, int64_t s1, int64_t s2, int64_t rem,
                        int64_t best, const int64_t *restrict nums) {
  int64_t hi = (s0 >= s1 && s0 >= s2) ? s0 : (s1 >= s2 ? s1 : s2);
  int64_t lo = (s0 <= s1 && s0 <= s2) ? s0 : (s1 <= s2 ? s1 : s2);
  if (idx == n) {
    int64_t diff = hi - lo;
    return diff < best ? diff : best;
  }
  if (hi - lo - rem >= best) return best;
  int64_t x = nums[idx], nrem = rem - x;
  best = bnb_3way(idx + 1, n, s0 + x, s1, s2, nrem, best, nums);
  if (s1 != s0) best = bnb_3way(idx + 1, n, s0, s1 + x, s2, nrem, best, nums);
  if (s2 != s1 && s2 != s0) best = bnb_3way(idx + 1, n, s0, s1, s2 + x, nrem, best, nums);
  return best;
}

int main(void) {
  int64_t *buf = (int64_t *)calloc(N_CKK * N_CKK, sizeof(int64_t));
  int64_t *nums3 = (int64_t *)calloc(N_KWAY, sizeof(int64_t));
  Tuple3 *tuples = (Tuple3 *)calloc(N_KWAY, sizeof(Tuple3));

  uint64_t t0 = clock_ns();
  uint64_t checksum = FNV_OFFSET;
  for (size_t inst = 0; inst < INSTANCES; inst++) {
    uint64_t rng = splitmix64(0x389055aa99cc1133ULL + (uint64_t)inst * 0x9e3779b97f4a7c15ULL);
    int64_t sum2 = 0;
    for (size_t i = 0; i < N_CKK; i++) {
      rng = splitmix64(rng);
      int64_t v = 1 + (int64_t)(rng & 0x0000000fffffffffULL);
      buf[i] = v;
      sum2 += v;
    }
    sort_desc(buf, N_CKK);
    uint64_t nd2 = 0;
    int64_t opt2 = ckk_2way(0, N_CKK, sum2, sum2, buf, &nd2);

    int64_t sum3 = 0;
    for (size_t i = 0; i < N_KWAY; i++) {
      rng = splitmix64(rng);
      int64_t v = 1 + (int64_t)(rng % 50000ULL);
      nums3[i] = v;
      sum3 += v;
    }
    sort_desc(nums3, N_KWAY);
    int64_t ldm3 = kway_kk_ldm(nums3, N_KWAY, tuples);
    int64_t opt3 = bnb_3way(0, N_KWAY, 0, 0, 0, sum3, ldm3, nums3);
    checksum = fnv_mix(fnv_mix(fnv_mix(fnv_mix(checksum, (uint64_t)opt2), nd2), (uint64_t)ldm3),
                       (uint64_t)opt3);
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0194_partition_kk_bnb checksum=%llu ns=%llu\n", (unsigned long long)checksum,
         (unsigned long long)(t1 - t0));

  free(buf);
  free(nums3);
  free(tuples);
  return 0;
}
