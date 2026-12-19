#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N = 100000, ROUNDS = 2 };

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

static void merge_run(const uint32_t *restrict s_in, const uint32_t *restrict e_in,
                      uint32_t *restrict s_out, uint32_t *restrict e_out,
                      size_t lo, size_t mid, size_t hi) {
  size_t i = lo, j = mid, k = lo;
  while (i < mid && j < hi) {
    uint32_t si = s_in[i], sj = s_in[j];
    if (si < sj || (si == sj && e_in[i] <= e_in[j])) {
      s_out[k] = si;
      e_out[k] = e_in[i];
      i++;
    } else {
      s_out[k] = sj;
      e_out[k] = e_in[j];
      j++;
    }
    k++;
  }
  while (i < mid) { s_out[k] = s_in[i]; e_out[k] = e_in[i]; i++; k++; }
  while (j < hi) { s_out[k] = s_in[j]; e_out[k] = e_in[j]; j++; k++; }
}

static void merge_pass(const uint32_t *restrict s_in, const uint32_t *restrict e_in,
                       uint32_t *restrict s_out, uint32_t *restrict e_out,
                       size_t n, size_t width) {
  for (size_t lo = 0; lo < n; ) {
    size_t mid = lo + width < n ? lo + width : n;
    size_t hi = mid + width < n ? mid + width : n;
    merge_run(s_in, e_in, s_out, e_out, lo, mid, hi);
    lo = hi;
  }
}

static uint64_t sort_and_merge(uint32_t *restrict sa, uint32_t *restrict ea,
                               uint32_t *restrict sb, uint32_t *restrict eb,
                               size_t n) {
  size_t width = 1;
  bool use_b = false;
  for (size_t pass = 0; width < n && pass < 24; pass++) {
    if (!use_b) merge_pass(sa, ea, sb, eb, n, width);
    else merge_pass(sb, eb, sa, ea, n, width);
    use_b = !use_b;
    width = (width * 2 < n) ? width * 2 : n;
  }
  const uint32_t *s_sorted = use_b ? sb : sa;
  const uint32_t *e_sorted = use_b ? eb : ea;
  uint32_t cur_s = s_sorted[0], cur_e = e_sorted[0];
  uint64_t merged_cnt = 1, total_cov = 0, h = 0xcbf29ce484222325ULL;
  for (size_t i = 1; i < n; i++) {
    uint32_t ns = s_sorted[i], ne = e_sorted[i];
    if (ns <= cur_e) {
      if (ne > cur_e) cur_e = ne;
    } else {
      total_cov += (uint64_t)(cur_e - cur_s);
      h = (h ^ ((uint64_t)cur_s ^ ((uint64_t)cur_e << 32))) * 0x100000001b3ULL;
      cur_s = ns;
      cur_e = ne;
      merged_cnt++;
    }
  }
  total_cov += (uint64_t)(cur_e - cur_s);
  h = (h ^ ((uint64_t)cur_s ^ ((uint64_t)cur_e << 32))) * 0x100000001b3ULL;
  return h ^ (merged_cnt * 0x9e3779b97f4a7c15ULL) ^ total_cov;
}

int main(void) {
  uint32_t *sa = (uint32_t *)calloc(N, sizeof(uint32_t));
  uint32_t *ea = (uint32_t *)calloc(N, sizeof(uint32_t));
  uint32_t *sb = (uint32_t *)calloc(N, sizeof(uint32_t));
  uint32_t *eb = (uint32_t *)calloc(N, sizeof(uint32_t));
  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    uint64_t rng = 0x19abcdef00000001ULL + (uint64_t)r * 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < N; i++) {
      rng = splitmix64(rng);
      uint32_t st = (uint32_t)(rng % 2000000ULL);
      uint32_t ln = (uint32_t)((rng >> 24) % 45ULL) + 1U;
      sa[i] = st;
      ea[i] = st + ln;
    }
    uint64_t res = sort_and_merge(sa, ea, sb, eb, N);
    h = (h ^ res) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT d19_interval_merge_sort_naive checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(sa);
  free(ea);
  free(sb);
  free(eb);
  return 0;
}
