#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N_BITS = 2097152, N_WORDS = 32768, SEL_STEP = 512, N_QUERIES = 500000 };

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

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) {
  return (h ^ v) * 0x100000001b3ULL;
}

static inline size_t select_word(uint64_t w, uint64_t k) {
  while (k > 0) { w &= (w - 1ULL); k--; }
  return (size_t)__builtin_ctzll(w);
}

typedef struct {
  uint64_t *words;
  uint64_t *counts;
  uint32_t *sel_inv;
  size_t n_words;
  size_t total_ones;
} Rank9Select;

static Rank9Select build_rank9(size_t n_words, uint64_t seed) {
  Rank9Select bv;
  bv.n_words = n_words;
  bv.words = (uint64_t *)malloc(n_words * sizeof(uint64_t));
  uint64_t rng = seed;
  for (size_t i = 0; i < n_words; i++) {
    rng = splitmix64(rng);
    bv.words[i] = ((i & 31) < 8) ? (rng & splitmix64(rng ^ 0x55555555ULL)) : rng;
  }
  size_t n_blocks = (n_words + 7) / 8;
  bv.counts = (uint64_t *)calloc((n_blocks + 1) * 2, sizeof(uint64_t));
  bv.sel_inv = (uint32_t *)malloc((n_words * 64 / SEL_STEP + 4) * sizeof(uint32_t));
  size_t sel_len = 0;
  uint64_t total = 0, next_sample = 0;

  for (size_t b = 0; b < n_blocks; b++) {
    bv.counts[b * 2] = total;
    uint64_t rel = 0, packed = 0;
    size_t base = b * 8;
    for (size_t j = 0; j < 8; j++) {
      uint64_t w = (base + j < n_words) ? bv.words[base + j] : 0ULL;
      uint64_t pc = (uint64_t)__builtin_popcountll(w);
      while (next_sample < total + pc) {
        size_t bit = select_word(w, next_sample - total);
        bv.sel_inv[sel_len++] = (uint32_t)(((base + j) << 6) + bit);
        next_sample += SEL_STEP;
      }
      total += pc;
      rel += pc;
      if (j < 7) packed |= (rel << (j * 9));
    }
    bv.counts[b * 2 + 1] = packed;
  }
  bv.counts[n_blocks * 2] = total;
  bv.total_ones = (size_t)total;
  return bv;
}

static inline uint64_t bv_rank1(const Rank9Select *restrict bv, size_t pos) {
  size_t word_idx = pos >> 6;
  size_t block = word_idx >> 3;
  size_t sub = word_idx & 7;
  uint64_t l1 = bv->counts[block * 2];
  uint64_t l2_word = bv->counts[block * 2 + 1];
  uint64_t l2 = (sub == 0) ? 0ULL : ((l2_word >> ((sub - 1) * 9)) & 511ULL);
  unsigned rem = (unsigned)(pos & 63U);
  uint64_t mask = (rem == 0) ? 0ULL : ((1ULL << rem) - 1ULL);
  return l1 + l2 + (uint64_t)__builtin_popcountll(bv->words[word_idx] & mask);
}

static inline size_t bv_select1(const Rank9Select *restrict bv, size_t k) {
  size_t sample_idx = k / SEL_STEP;
  size_t start_bit = bv->sel_inv[sample_idx];
  size_t rem = k - sample_idx * SEL_STEP;
  size_t w = start_bit >> 6;
  unsigned boff = (unsigned)(start_bit & 63U);
  uint64_t word = bv->words[w] & (~0ULL << boff);
  while (w < bv->n_words) {
    size_t pc = (size_t)__builtin_popcountll(word);
    if (rem < pc) return (w << 6) + select_word(word, rem);
    rem -= pc;
    w++;
    if (w < bv->n_words) word = bv->words[w];
  }
  return N_BITS;
}

int main(void) {
  Rank9Select bv = build_rank9(N_WORDS, 0x864cafebabe12345ULL);
  uint64_t rng = 0x8649876543210fedULL;
  uint64_t checksum = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t q = 0; q < N_QUERIES; q++) {
    rng = splitmix64(rng);
    if ((q & 1) == 0) {
      checksum = fnv_mix(checksum, bv_rank1(&bv, (size_t)(rng % N_BITS)));
    } else {
      checksum = fnv_mix(checksum, bv_select1(&bv, (size_t)(rng % bv.total_ones)));
    }
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0433_succinct_rank9_select checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(bv.sel_inv); free(bv.counts); free(bv.words);
  return 0;
}
