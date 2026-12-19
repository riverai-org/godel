#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static const size_t SEQ_LEN = 500000;
static const uint32_t IM = 139968;
static const uint32_t IA = 3877;
static const uint32_t IC = 29573;
static const uint64_t EMPTY_KEY = 0xffffffffffffffffULL;
static const size_t HT_CAP = 1048576;
static const size_t HT_MASK = 1048575;
static const uint64_t FNV_OFFSET = 14695981039346656037ULL;
static const uint64_t FNV_PRIME = 1099511628211ULL;

static inline uint32_t lcg_next(uint32_t seed) {
  return (seed * IA + IC) % IM;
}

static inline uint64_t encode_base(uint8_t c) {
  if (c == 'a' || c == 'A') return 0;
  if (c == 'c' || c == 'C') return 1;
  if (c == 'g' || c == 'G') return 2;
  return 3;
}

static inline size_t hash_kmer(uint64_t key) {
  uint64_t x = key ^ (key >> 33);
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ULL;
  return (size_t)(x ^ (x >> 33));
}

static inline void ht_inc(uint64_t *restrict keys, uint32_t *restrict vals,
                          size_t cap, size_t mask, uint64_t key) {
  size_t idx = hash_kmer(key) & mask;
  for (size_t step = 0; step < cap; step++) {
    uint64_t cur = keys[idx];
    if (cur == key) {
      vals[idx]++;
      return;
    }
    if (cur == EMPTY_KEY) {
      keys[idx] = key;
      vals[idx] = 1;
      return;
    }
    idx = (idx + 1) & mask;
  }
}

static uint32_t ht_get(const uint64_t *restrict keys, const uint32_t *restrict vals,
                       size_t cap, size_t mask, uint64_t key) {
  size_t idx = hash_kmer(key) & mask;
  for (size_t step = 0; step < cap; step++) {
    uint64_t cur = keys[idx];
    if (cur == key) return vals[idx];
    if (cur == EMPTY_KEY) return 0;
    idx = (idx + 1) & mask;
  }
  return 0;
}

static void count_kmers(const uint8_t *restrict seq, size_t n, size_t k,
                        uint64_t *restrict keys, uint32_t *restrict vals,
                        size_t cap, size_t mask) {
  for (size_t i = 0; i < cap; i++) {
    keys[i] = EMPTY_KEY;
    vals[i] = 0;
  }
  uint64_t k_mask = (1ULL << (2 * k)) - 1ULL;
  uint64_t code = 0;
  size_t i = 0;
  for (; i < k - 1; i++) {
    code = (code << 2) | encode_base(seq[i]);
  }
  for (; i < n; i++) {
    code = ((code << 2) | encode_base(seq[i])) & k_mask;
    ht_inc(keys, vals, cap, mask, code);
  }
}

static inline uint64_t fnv_u32(uint64_t h, uint32_t v) {
  return (h ^ (uint64_t)v) * FNV_PRIME;
}

static uint64_t run_knucleotide(const uint8_t *restrict seq,
                                uint64_t *restrict keys, uint32_t *restrict vals) {
  uint64_t h = FNV_OFFSET;
  count_kmers(seq, SEQ_LEN, 1, keys, vals, 16, 15);
  for (uint64_t b = 0; b < 4; b++) {
    h = fnv_u32(h, ht_get(keys, vals, 16, 15, b));
  }
  count_kmers(seq, SEQ_LEN, 2, keys, vals, 64, 63);
  for (uint64_t b = 0; b < 16; b++) {
    h = fnv_u32(h, ht_get(keys, vals, 64, 63, b));
  }
  count_kmers(seq, SEQ_LEN, 3, keys, vals, 256, 255);
  h = fnv_u32(h, ht_get(keys, vals, 256, 255, 43));
  count_kmers(seq, SEQ_LEN, 4, keys, vals, 1024, 1023);
  h = fnv_u32(h, ht_get(keys, vals, 1024, 1023, 172));
  count_kmers(seq, SEQ_LEN, 6, keys, vals, 16384, 16383);
  h = fnv_u32(h, ht_get(keys, vals, 16384, 16383, 2767));
  count_kmers(seq, SEQ_LEN, 12, keys, vals, HT_CAP, HT_MASK);
  h = fnv_u32(h, ht_get(keys, vals, HT_CAP, HT_MASK, 11337487ULL));
  count_kmers(seq, SEQ_LEN, 18, keys, vals, HT_CAP, HT_MASK);
  h = fnv_u32(h, ht_get(keys, vals, HT_CAP, HT_MASK, 46438350027ULL));
  return h;
}

int main(void) {
  uint32_t seed = 42;
  for (size_t i = 0; i < 300000; i++) {
    seed = lcg_next(seed);
  }
  double p0 = 0.3029549426680;
  double p1 = p0 + 0.1979883004921;
  double p2 = p1 + 0.1975473066391;
  uint8_t *seq = (uint8_t *)malloc(SEQ_LEN);
  const double im_f = 139968.0;
  for (size_t i = 0; i < SEQ_LEN; i++) {
    seed = lcg_next(seed);
    double r = (double)seed / im_f;
    if (r < p0) seq[i] = 'a';
    else if (r < p1) seq[i] = 'c';
    else if (r < p2) seq[i] = 'g';
    else seq[i] = 't';
  }
  uint64_t *keys = (uint64_t *)malloc(HT_CAP * sizeof(uint64_t));
  uint32_t *vals = (uint32_t *)malloc(HT_CAP * sizeof(uint32_t));
  uint64_t t0 = clock_ns();
  uint64_t checksum = run_knucleotide(seq, keys, vals);
  uint64_t t1 = clock_ns();
  printf("RESULT b0005_k_nucleotide checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(seq);
  free(keys);
  free(vals);
  return 0;
}
