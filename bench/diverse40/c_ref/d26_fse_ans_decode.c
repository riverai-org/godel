#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum {
  TABLE_LOG = 11, TABLE_SIZE = 2048, TABLE_MASK = 2047,
  NSYMS = 32, TOTAL_SYMS = 6000000, STREAM_WORDS = 1048576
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

static inline uint32_t high_bit_u32(uint32_t v) {
  uint32_t b = 0;
  while (v > 1 && b < 31) {
    v >>= 1;
    b++;
  }
  return b;
}

static void build_fse_table(uint8_t *restrict t_sym, uint8_t *restrict t_nbits,
                            uint16_t *restrict t_base) {
  uint32_t freq[32] = {
    254, 200, 160, 140, 120, 110, 100, 90,
    80, 74, 68, 62, 56, 52, 48, 44,
    40, 38, 36, 34, 32, 30, 28, 26,
    24, 22, 20, 18, 16, 14, 12, 10
  };
  uint32_t next_state[32];
  for (size_t s = 0; s < NSYMS; s++) next_state[s] = freq[s];
  size_t pos = 0;
  const size_t step = 1283;
  for (size_t s = 0; s < NSYMS; s++) {
    for (uint32_t k = 0; k < freq[s]; k++) {
      t_sym[pos] = (uint8_t)s;
      pos = (pos + step) & TABLE_MASK;
    }
  }
  for (size_t u = 0; u < TABLE_SIZE; u++) {
    size_t s = (size_t)(t_sym[u] & 31U);
    uint32_t st = next_state[s]++;
    uint32_t hb = st > 0 ? high_bit_u32(st) : 0;
    uint32_t nb = hb < TABLE_LOG ? TABLE_LOG - hb : 0;
    t_nbits[u] = (uint8_t)nb;
    uint32_t base = ((st << (nb & 31U)) - (uint32_t)TABLE_SIZE) & (uint32_t)TABLE_MASK;
    t_base[u] = (uint16_t)base;
  }
}

static uint64_t fse_decode_2way(const uint64_t *restrict words,
                                const uint8_t *restrict t_sym,
                                const uint8_t *restrict t_nbits,
                                const uint16_t *restrict t_base,
                                size_t n_pairs) {
  size_t s1 = 17, s2 = 1031;
  size_t w_idx = 0;
  uint32_t bit_pos = 0;
  uint64_t cur_word = words[0];
  uint64_t h1 = 0xcbf29ce484222325ULL;
  uint64_t h2 = 0x9e3779b97f4a7c15ULL;
  for (size_t i = 0; i < n_pairs; i++) {
    if (bit_pos >= 40) {
      w_idx = (w_idx + 1) & (STREAM_WORDS - 1);
      cur_word = words[w_idx];
      bit_pos = 0;
    }
    uint64_t sym1 = (uint64_t)t_sym[s1];
    uint32_t nb1 = (uint32_t)t_nbits[s1];
    size_t b1 = (size_t)t_base[s1];
    uint64_t m1 = (1ULL << (nb1 & 15U)) - 1ULL;
    size_t add1 = (size_t)((cur_word >> (bit_pos & 63U)) & m1) & TABLE_MASK;
    bit_pos += nb1;
    s1 = (b1 + add1) & TABLE_MASK;
    h1 = (h1 ^ sym1) * 0x100000001b3ULL;

    uint64_t sym2 = (uint64_t)t_sym[s2];
    uint32_t nb2 = (uint32_t)t_nbits[s2];
    size_t b2 = (size_t)t_base[s2];
    uint64_t m2 = (1ULL << (nb2 & 15U)) - 1ULL;
    size_t add2 = (size_t)((cur_word >> (bit_pos & 63U)) & m2) & TABLE_MASK;
    bit_pos += nb2;
    s2 = (b2 + add2) & TABLE_MASK;
    h2 = (h2 ^ sym2) * 0x100000001b3ULL;
  }
  return h1 ^ (h2 << 1);
}

int main(void) {
  uint8_t t_sym[TABLE_SIZE], t_nbits[TABLE_SIZE];
  uint16_t t_base[TABLE_SIZE];
  build_fse_table(t_sym, t_nbits, t_base);
  uint64_t *words = (uint64_t *)calloc(STREAM_WORDS, sizeof(uint64_t));
  uint64_t rng = 0x26f5e0a912345678ULL;
  for (size_t i = 0; i < STREAM_WORDS; i++) {
    rng = splitmix64(rng);
    words[i] = rng;
  }
  uint64_t t0 = clock_ns();
  uint64_t h = fse_decode_2way(words, t_sym, t_nbits, t_base, TOTAL_SYMS / 2);
  uint64_t t1 = clock_ns();
  printf("RESULT d26_fse_ans_decode checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(words);
  return 0;
}
