#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_VALS = 131072, N_BUCKETS = 64, N_MCV = 16, N_QUERIES = 16384 };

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

typedef struct { uint32_t lo, hi, rows, ndv; } HistBucket;
typedef struct { uint32_t val, freq; } McvEntry;
typedef struct { HistBucket buckets[N_BUCKETS]; McvEntry mcvs[N_MCV]; size_t mcv_len; } EquiDepthHist;

static void radix_sort_u32(uint32_t *restrict a, uint32_t *restrict tmp) {
  size_t cnt[256];
  for (unsigned pass = 0; pass < 4; pass++) {
    unsigned sh = pass * 8;
    const uint32_t *restrict src = (pass & 1) ? tmp : a;
    uint32_t *restrict dst = (pass & 1) ? a : tmp;
    memset(cnt, 0, sizeof(cnt));
    for (size_t i = 0; i < N_VALS; i++) cnt[(src[i] >> sh) & 0xffU]++;
    size_t sum = 0;
    for (size_t b = 0; b < 256; b++) { size_t c = cnt[b]; cnt[b] = sum; sum += c; }
    for (size_t i = 0; i < N_VALS; i++) dst[cnt[(src[i] >> sh) & 0xffU]++] = src[i];
  }
}

static void hist_record_mcv(EquiDepthHist *restrict h, uint32_t val, uint32_t freq) {
  for (size_t i = 0; i < h->mcv_len; i++) {
    if (h->mcvs[i].val == val) { h->mcvs[i].freq += freq; return; }
  }
  if (h->mcv_len < N_MCV) { h->mcvs[h->mcv_len++] = (McvEntry){val, freq}; return; }
  size_t min_i = 0; uint32_t min_f = h->mcvs[0].freq;
  for (size_t i = 1; i < N_MCV; i++) if (h->mcvs[i].freq < min_f) { min_f = h->mcvs[i].freq; min_i = i; }
  if (freq > min_f) h->mcvs[min_i] = (McvEntry){val, freq};
}

static void hist_build(EquiDepthHist *restrict h, const uint32_t *restrict sorted) {
  h->mcv_len = 0;
  size_t per_b = N_VALS / N_BUCKETS;
  for (size_t b = 0; b < N_BUCKETS; b++) {
    size_t s = b * per_b, e = s + per_b;
    uint32_t lo = sorted[s], hi = sorted[e - 1], prev = lo, ndv = 1, run = 1;
    for (size_t i = s + 1; i < e; i++) {
      uint32_t v = sorted[i];
      if (v == prev) run++;
      else {
        if (run >= 200U) hist_record_mcv(h, prev, run);
        prev = v; run = 1; ndv++;
      }
    }
    if (run >= 200U) hist_record_mcv(h, prev, run);
    h->buckets[b] = (HistBucket){lo, hi, (uint32_t)per_b, ndv};
  }
}

static inline uint64_t hist_estimate(const EquiDepthHist *restrict h, uint32_t lo, uint32_t hi) {
  uint64_t est = 0;
  for (size_t i = 0; i < N_BUCKETS; i++) {
    HistBucket b = h->buckets[i];
    if (b.hi < lo || b.lo > hi) continue;
    if (b.lo >= lo && b.hi <= hi) est += b.rows;
    else {
      uint32_t ov_lo = lo > b.lo ? lo : b.lo;
      uint32_t ov_hi = hi < b.hi ? hi : b.hi;
      uint64_t span = (uint64_t)(b.hi - b.lo) + 1ULL;
      uint64_t ov = (uint64_t)(ov_hi - ov_lo) + 1ULL;
      est += ((uint64_t)b.rows * ov) / span;
    }
  }
  for (size_t i = 0; i < h->mcv_len; i++) {
    if (h->mcvs[i].val >= lo && h->mcvs[i].val <= hi) est += h->mcvs[i].freq >> 2;
  }
  return est;
}

int main(void) {
  uint32_t *base_vals = (uint32_t *)malloc(N_VALS * sizeof(uint32_t));
  uint32_t *work = (uint32_t *)malloc(N_VALS * sizeof(uint32_t));
  uint32_t *tmp = (uint32_t *)malloc(N_VALS * sizeof(uint32_t));
  uint32_t *q_lo = (uint32_t *)malloc(N_QUERIES * sizeof(uint32_t));
  uint32_t *q_hi = (uint32_t *)malloc(N_QUERIES * sizeof(uint32_t));

  uint64_t rng = 0x95b1570095b15701ULL;
  for (size_t i = 0; i < N_VALS; i++) {
    rng = splitmix64(rng);
    base_vals[i] = ((rng & 7ULL) == 0ULL) ? (uint32_t)(((rng >> 3) & 15ULL) * 50000ULL)
                                          : (uint32_t)((rng >> 3) & 0x000fffffULL);
  }
  for (size_t q = 0; q < N_QUERIES; q++) {
    rng = splitmix64(rng);
    uint32_t a = (uint32_t)(rng & 0x000fffffULL), b = (uint32_t)((rng >> 20) & 0x000fffffULL);
    q_lo[q] = a < b ? a : b;
    q_hi[q] = a < b ? b : a;
  }

  EquiDepthHist hist;
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 4; round++) {
    uint32_t tw = (uint32_t)round * 17U;
    for (size_t i = 0; i < N_VALS; i++) work[i] = (base_vals[i] + tw) & 0x000fffffU;
    radix_sort_u32(work, tmp);
    hist_build(&hist, work);
    uint64_t est_sum = 0;
    for (size_t q = 0; q < N_QUERIES; q++) est_sum += hist_estimate(&hist, q_lo[q], q_hi[q]);
    checksum = (checksum ^ est_sum ^ (uint64_t)hist.mcv_len) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0049_equidepth_histogram checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(base_vals); free(work); free(tmp); free(q_lo); free(q_hi);
  return 0;
}
