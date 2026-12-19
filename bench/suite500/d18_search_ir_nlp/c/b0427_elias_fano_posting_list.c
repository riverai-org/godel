#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N_POSTINGS = 65536, SELECT_BLOCK = 256, N_QUERIES = 180000 };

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

static inline size_t floor_log2_u64(uint64_t x) {
  size_t r = 0;
  while (x > 1ULL) {
    x >>= 1;
    r++;
  }
  return r;
}

static inline size_t select_in_word(uint64_t w, uint64_t k) {
  while (k > 0) {
    w &= (w - 1ULL);
    k--;
  }
  return (size_t)__builtin_ctzll(w);
}

typedef struct {
  size_t n;
  uint64_t universe;
  size_t low_bits;
  uint64_t low_mask;
  uint64_t *low_words;
  uint64_t *high_words;
  size_t high_bit_len;
  uint32_t *sel1_pos;
  uint32_t *sel0_pos;
  uint32_t *word_ones;
} EliasFano;

static EliasFano ef_build(const uint64_t *restrict vals, size_t n) {
  EliasFano ef;
  ef.n = n;
  ef.universe = (n == 0) ? 1ULL : (vals[n - 1] + 1ULL);
  uint64_t ratio = ef.universe / (n > 0 ? (uint64_t)n : 1ULL);
  ef.low_bits = (ratio > 1ULL) ? floor_log2_u64(ratio) : 0;
  ef.low_mask = (ef.low_bits == 0) ? 0ULL : ((1ULL << ef.low_bits) - 1ULL);

  size_t total_low = n * ef.low_bits;
  size_t low_wcnt = (total_low + 63) / 64 + 2;
  ef.low_words = (uint64_t *)calloc(low_wcnt, sizeof(uint64_t));

  size_t max_hi = (size_t)(ef.universe >> ef.low_bits);
  ef.high_bit_len = n + max_hi + 2;
  size_t high_wcnt = (ef.high_bit_len + 63) / 64 + 1;
  ef.high_words = (uint64_t *)calloc(high_wcnt, sizeof(uint64_t));

  for (size_t i = 0; i < n; i++) {
    uint64_t v = vals[i];
    if (ef.low_bits > 0) {
      uint64_t lo = v & ef.low_mask;
      size_t bit_pos = i * ef.low_bits;
      size_t widx = bit_pos >> 6;
      unsigned boff = (unsigned)(bit_pos & 63U);
      ef.low_words[widx] |= (lo << boff);
      if (boff + ef.low_bits > 64) {
        ef.low_words[widx + 1] |= (lo >> (64U - boff));
      }
    }
    size_t hi_pos = i + (size_t)(v >> ef.low_bits);
    ef.high_words[hi_pos >> 6] |= (1ULL << (hi_pos & 63U));
  }

  ef.word_ones = (uint32_t *)malloc((high_wcnt + 1) * sizeof(uint32_t));
  ef.sel1_pos = (uint32_t *)malloc((n / SELECT_BLOCK + 4) * sizeof(uint32_t));
  ef.sel0_pos = (uint32_t *)malloc((max_hi / SELECT_BLOCK + 4) * sizeof(uint32_t));
  size_t s1_len = 0, s0_len = 0;
  size_t ones_seen = 0, zeros_seen = 0;

  for (size_t w = 0; w < high_wcnt; w++) {
    ef.word_ones[w] = (uint32_t)ones_seen;
    uint64_t word = ef.high_words[w];
    size_t pc = (size_t)__builtin_popcountll(word);
    size_t zc = 64 - pc;
    size_t next_ones = ones_seen + pc;
    size_t next_zeros = zeros_seen + zc;
    while (s1_len * SELECT_BLOCK < next_ones) {
      size_t target = s1_len * SELECT_BLOCK - ones_seen;
      size_t bit = select_in_word(word, target);
      ef.sel1_pos[s1_len++] = (uint32_t)((w << 6) + bit);
    }
    while (s0_len * SELECT_BLOCK < next_zeros) {
      size_t target = s0_len * SELECT_BLOCK - zeros_seen;
      size_t bit = select_in_word(~word, target);
      ef.sel0_pos[s0_len++] = (uint32_t)((w << 6) + bit);
    }
    ones_seen = next_ones;
    zeros_seen = next_zeros;
  }
  ef.word_ones[high_wcnt] = (uint32_t)ones_seen;
  return ef;
}

static inline uint64_t ef_read_low(const EliasFano *restrict ef, size_t i) {
  if (ef->low_bits == 0) return 0ULL;
  size_t bit_pos = i * ef->low_bits;
  size_t widx = bit_pos >> 6;
  unsigned boff = (unsigned)(bit_pos & 63U);
  uint64_t lo = ef->low_words[widx] >> boff;
  if (boff + ef->low_bits > 64) {
    lo |= (ef->low_words[widx + 1] << (64U - boff));
  }
  return lo & ef->low_mask;
}

static inline size_t ef_select1(const EliasFano *restrict ef, size_t k) {
  size_t blk = k / SELECT_BLOCK;
  size_t rem = k - blk * SELECT_BLOCK;
  size_t start_bit = ef->sel1_pos[blk];
  size_t w = start_bit >> 6;
  unsigned boff = (unsigned)(start_bit & 63U);
  uint64_t word = ef->high_words[w] & (~0ULL << boff);
  for (;;) {
    size_t pc = (size_t)__builtin_popcountll(word);
    if (rem < pc) return (w << 6) + select_in_word(word, rem);
    rem -= pc;
    word = ef->high_words[++w];
  }
}

static inline size_t ef_select0(const EliasFano *restrict ef, size_t k) {
  size_t blk = k / SELECT_BLOCK;
  size_t rem = k - blk * SELECT_BLOCK;
  size_t start_bit = ef->sel0_pos[blk];
  size_t w = start_bit >> 6;
  unsigned boff = (unsigned)(start_bit & 63U);
  uint64_t word = (~ef->high_words[w]) & (~0ULL << boff);
  for (;;) {
    size_t zc = (size_t)__builtin_popcountll(word);
    if (rem < zc) return (w << 6) + select_in_word(word, rem);
    rem -= zc;
    word = ~ef->high_words[++w];
  }
}

static inline uint64_t ef_access(const EliasFano *restrict ef, size_t i) {
  uint64_t hi = (uint64_t)(ef_select1(ef, i) - i);
  return (hi << ef->low_bits) | ef_read_low(ef, i);
}

static uint64_t ef_next_geq(const EliasFano *restrict ef, uint64_t target) {
  if (target >= ef->universe) return ef->universe;
  size_t hi_t = (size_t)(target >> ef->low_bits);
  uint64_t lo_t = target & ef->low_mask;
  size_t pos = (hi_t == 0) ? 0 : (ef_select0(ef, hi_t - 1) + 1);
  size_t idx = pos - hi_t;
  size_t hi = hi_t;
  while (idx < ef->n) {
    size_t w = pos >> 6;
    unsigned bit = (unsigned)(pos & 63U);
    if ((ef->high_words[w] >> bit) & 1ULL) {
      uint64_t lo = ef_read_low(ef, idx);
      if (hi > hi_t || lo >= lo_t) return ((uint64_t)hi << ef->low_bits) | lo;
      idx++;
      pos++;
    } else {
      hi++;
      pos++;
    }
  }
  return ef->universe;
}

int main(void) {
  uint64_t *vals = (uint64_t *)malloc(N_POSTINGS * sizeof(uint64_t));
  uint64_t rng = 0x853e11a5fa001122ULL;
  uint64_t cur = 3;
  for (size_t i = 0; i < N_POSTINGS; i++) {
    rng = splitmix64(rng);
    cur += 1ULL + (rng & 31ULL) + ((rng >> 16) & 63ULL);
    vals[i] = cur;
  }
  EliasFano ef = ef_build(vals, N_POSTINGS);
  free(vals);

  rng = 0x8539988776655443ULL;
  uint64_t checksum = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t q = 0; q < N_QUERIES; q++) {
    rng = splitmix64(rng);
    if ((q & 3) == 0) {
      size_t idx = (size_t)(rng % N_POSTINGS);
      checksum = fnv_mix(checksum, ef_access(&ef, idx));
    } else {
      uint64_t target = rng % (ef.universe + 64ULL);
      checksum = fnv_mix(checksum, ef_next_geq(&ef, target));
    }
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0427_elias_fano_posting_list checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(ef.low_words);
  free(ef.high_words);
  free(ef.sel1_pos);
  free(ef.sel0_pos);
  free(ef.word_ones);
  return 0;
}
