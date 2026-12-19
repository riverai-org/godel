#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N_VERTS = 512, DEG = 48, N_EDGES = 24576 };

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

static inline size_t leapfrog_seek(const uint16_t *restrict arr, size_t lo0, size_t hi, uint16_t target) {
  if (lo0 >= hi || arr[lo0] >= target) return lo0;
  size_t step = 1, prev = lo0, cur = lo0 + 1;
  while (cur < hi && arr[cur] < target) {
    prev = cur; step <<= 1; cur = prev + step < hi ? prev + step : hi;
  }
  size_t lo = prev, bound = cur < hi ? cur + 1 : hi;
  while (lo < bound) {
    size_t mid = lo + ((bound - lo) >> 1);
    if (arr[mid] < target) lo = mid + 1; else bound = mid;
  }
  return lo;
}

typedef struct {
  uint32_t offsets[N_VERTS + 1];
  uint16_t targets[N_EDGES];
  uint32_t weights[N_EDGES];
} SortedTrie;

static void build_trie(SortedTrie *restrict tr, uint64_t seed) {
  uint64_t rng = seed;
  for (size_t u = 0; u < N_VERTS; u++) {
    tr->offsets[u] = (uint32_t)(u * DEG);
    size_t base = u * DEG;
    size_t cur = (size_t)splitmix64(rng) & 7;
    for (size_t d = 0; d < DEG; d++) {
      rng = splitmix64(rng);
      tr->targets[base + d] = (uint16_t)((cur + d * 10 + ((size_t)rng & 7)) % N_VERTS);
      tr->weights[base + d] = (uint32_t)((rng >> 16) & 65535ULL);
    }
    for (size_t i = 1; i < DEG; i++) {
      uint16_t tk = tr->targets[base + i]; uint32_t tw = tr->weights[base + i];
      size_t j = i;
      while (j > 0 && tr->targets[base + j - 1] > tk) {
        tr->targets[base + j] = tr->targets[base + j - 1];
        tr->weights[base + j] = tr->weights[base + j - 1];
        j--;
      }
      tr->targets[base + j] = tk; tr->weights[base + j] = tw;
    }
    for (size_t i = 1; i < DEG; i++) {
      if (tr->targets[base + i] <= tr->targets[base + i - 1]) {
        uint16_t nxt = (uint16_t)(tr->targets[base + i - 1] + 1U);
        tr->targets[base + i] = nxt < N_VERTS ? nxt : (uint16_t)(N_VERTS - 1);
      }
    }
  }
  tr->offsets[N_VERTS] = N_EDGES;
}

static void triangle_join(const SortedTrie *restrict r, const SortedTrie *restrict s,
                          const SortedTrie *restrict t, uint64_t *restrict out_c, uint64_t *restrict out_a) {
  uint64_t total_cnt = 0, total_acc = 0;
  for (size_t a = 0; a < N_VERTS; a++) {
    size_t r_lo = r->offsets[a], r_hi = r->offsets[a + 1];
    size_t t_lo0 = t->offsets[a], t_hi = t->offsets[a + 1];
    for (size_t ir = r_lo; ir < r_hi; ir++) {
      size_t b = r->targets[ir];
      uint64_t w_ab = r->weights[ir];
      size_t is = s->offsets[b], s_hi = s->offsets[b + 1], it = t_lo0;
      while (is < s_hi && it < t_hi) {
        uint16_t cs = s->targets[is], ct = t->targets[it];
        if (cs == ct) {
          total_cnt++;
          total_acc += (w_ab ^ (uint64_t)s->weights[is] ^ (uint64_t)t->weights[it]) * ((uint64_t)cs | 1ULL);
          is++; it++;
        } else if (cs < ct) is = leapfrog_seek(s->targets, is + 1, s_hi, ct);
        else it = leapfrog_seek(t->targets, it + 1, t_hi, cs);
      }
    }
  }
  *out_c = total_cnt; *out_a = total_acc;
}

int main(void) {
  SortedTrie *r = (SortedTrie *)malloc(sizeof(SortedTrie));
  SortedTrie *s = (SortedTrie *)malloc(sizeof(SortedTrie));
  SortedTrie *t = (SortedTrie *)malloc(sizeof(SortedTrie));
  build_trie(r, 0x961eaf0011111111ULL);
  build_trie(s, 0x961eaf0022222222ULL);
  build_trie(t, 0x961eaf0033333333ULL);

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 4; round++) {
    uint64_t cnt = 0, acc = 0;
    if ((round & 1) == 0) triangle_join(r, s, t, &cnt, &acc);
    else triangle_join(s, t, r, &cnt, &acc);
    uint64_t w_sum = 0;
    for (size_t i = 0; i < 64; i++) w_sum += r->weights[i];
    checksum = (checksum ^ cnt ^ acc ^ w_sum ^ (uint64_t)round) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0050_leapfrog_triejoin checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(r); free(s); free(t);
  return 0;
}
