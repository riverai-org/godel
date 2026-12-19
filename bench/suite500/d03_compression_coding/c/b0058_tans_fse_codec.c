#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
  BLOCK_LEN = 65536,
  ROUNDS = 16,
  TABLE_LOG = 11,
  TABLE_SIZE = 2048,
  TABLE_MASK = 2047,
  NSYMS = 32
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

static inline uint32_t high_bit(uint32_t v) {
  return (v > 1) ? (31U - (uint32_t)__builtin_clz(v)) : 0U;
}

static void fill_syms(uint8_t *restrict dst, uint64_t seed0) {
  uint64_t rng = seed0;
  for (size_t i = 0; i < BLOCK_LEN; i++) {
    rng = splitmix64(rng);
    uint64_t r = rng & 255ULL;
    uint64_t s;
    if (r < 112) s = r & 3ULL;
    else if (r < 184) s = 4 + ((r - 112) & 7ULL);
    else if (r < 232) s = 12 + ((r - 184) & 7ULL);
    else s = 20 + ((rng >> 8) % 12ULL);
    dst[i] = (uint8_t)s;
  }
}

static void normalize_freq(const uint8_t *restrict src, uint32_t *restrict norm) {
  uint32_t raw[NSYMS] = {0};
  for (size_t i = 0; i < BLOCK_LEN; i++) raw[src[i] & 31U]++;
  uint32_t total = 0;
  size_t max_s = 0;
  for (size_t s = 0; s < NSYMS; s++) {
    uint32_t v = (uint32_t)(((uint64_t)raw[s] * TABLE_SIZE) / BLOCK_LEN);
    norm[s] = (v == 0) ? 1U : v;
    total += norm[s];
    if (raw[s] > raw[max_s]) max_s = s;
  }
  while (total > TABLE_SIZE) {
    size_t best = 0;
    for (size_t s = 0; s < NSYMS; s++) {
      if (norm[s] > norm[best]) best = s;
    }
    if (norm[best] <= 1) break;
    norm[best]--;
    total--;
  }
  if (total < TABLE_SIZE) norm[max_s] += (TABLE_SIZE - total);
}

static void build_tans_tables(const uint32_t *restrict norm, uint16_t *restrict enc_table,
                              uint32_t *restrict sym_delta_nb, int32_t *restrict sym_delta_st,
                              uint8_t *restrict dec_sym, uint8_t *restrict dec_nbits,
                              uint16_t *restrict dec_base) {
  const size_t step = (TABLE_SIZE >> 1) + (TABLE_SIZE >> 3) + 3;
  size_t pos = 0;
  for (size_t s = 0; s < NSYMS; s++) {
    for (uint32_t k = 0; k < norm[s]; k++) {
      dec_sym[pos] = (uint8_t)s;
      pos = (pos + step) & TABLE_MASK;
    }
  }
  uint32_t cum[NSYMS + 1] = {0};
  for (size_t s = 0; s < NSYMS; s++) cum[s + 1] = cum[s] + norm[s];
  uint32_t next_st[NSYMS], sym_pos[NSYMS];
  for (size_t s = 0; s < NSYMS; s++) {
    next_st[s] = norm[s];
    sym_pos[s] = cum[s];
    uint32_t max_bits_out = TABLE_LOG - high_bit(norm[s]);
    uint32_t min_state_plus = norm[s] << max_bits_out;
    sym_delta_nb[s] = (max_bits_out << 16) - min_state_plus;
    sym_delta_st[s] = (int32_t)cum[s] - (int32_t)norm[s];
  }
  for (size_t u = 0; u < TABLE_SIZE; u++) {
    size_t s = dec_sym[u] & 31U;
    uint32_t st = next_st[s]++;
    uint32_t nb = TABLE_LOG - high_bit(st);
    dec_nbits[u] = (uint8_t)nb;
    dec_base[u] = (uint16_t)((st << nb) - TABLE_SIZE);
    enc_table[sym_pos[s]++ & TABLE_MASK] = (uint16_t)(u + TABLE_SIZE);
  }
}

typedef struct {
  size_t nbytes;
  uint32_t init_state;
  uint32_t rem_bits;
} TansRes;

static TansRes tans_encode(const uint8_t *restrict src, const uint16_t *restrict enc_table,
                           const uint32_t *restrict sym_delta_nb,
                           const int32_t *restrict sym_delta_st, uint8_t *restrict bit_out) {
  uint32_t state = TABLE_SIZE;
  uint64_t acc = 0;
  uint32_t bits = 0;
  size_t op = 0;
  for (size_t idx = BLOCK_LEN; idx > 0; idx--) {
    size_t s = src[idx - 1] & 31U;
    uint32_t nb = (state + sym_delta_nb[s]) >> 16;
    uint64_t mask = (1ULL << nb) - 1ULL;
    acc |= ((uint64_t)state & mask) << bits;
    bits += nb;
    while (bits >= 8) {
      bit_out[op++] = (uint8_t)(acc & 255ULL);
      acc >>= 8;
      bits -= 8;
    }
    int32_t shifted = (int32_t)(state >> nb);
    size_t tidx = (size_t)(uint32_t)(shifted + sym_delta_st[s]) & TABLE_MASK;
    state = (uint32_t)enc_table[tidx];
  }
  if (bits > 0) bit_out[op++] = (uint8_t)(acc & 255ULL);
  TansRes res = {op, state - TABLE_SIZE, bits};
  return res;
}

static void tans_decode(const uint8_t *restrict bit_in, size_t nbytes, uint32_t init_state,
                        uint32_t rem_bits, const uint8_t *restrict dec_sym,
                        const uint8_t *restrict dec_nbits, const uint16_t *restrict dec_base,
                        uint8_t *restrict dst) {
  size_t state = (size_t)init_state & TABLE_MASK;
  size_t ip = nbytes;
  uint64_t acc = 0;
  uint32_t avail = 0;
  if (rem_bits > 0 && ip > 0) {
    acc = (uint64_t)bit_in[--ip] & ((1ULL << rem_bits) - 1ULL);
    avail = rem_bits;
  }
  for (size_t i = 0; i < BLOCK_LEN; i++) {
    dst[i] = dec_sym[state];
    uint32_t nb = dec_nbits[state] & 15U;
    while (avail < nb && ip > 0) {
      acc = (acc << 8) | (uint64_t)bit_in[--ip];
      avail += 8;
    }
    uint32_t shift = (avail >= nb) ? (avail - nb) : 0;
    size_t bits = (size_t)((acc >> shift) & ((1ULL << nb) - 1ULL));
    avail = shift;
    state = ((size_t)dec_base[state] + bits) & TABLE_MASK;
  }
}

int main(void) {
  uint8_t *src = (uint8_t *)malloc(BLOCK_LEN);
  uint8_t *dst = (uint8_t *)malloc(BLOCK_LEN);
  uint8_t *bit_buf = (uint8_t *)malloc(BLOCK_LEN * 2);
  uint32_t norm[NSYMS], sym_delta_nb[NSYMS];
  int32_t sym_delta_st[NSYMS];
  uint16_t enc_table[TABLE_SIZE], dec_base[TABLE_SIZE];
  uint8_t dec_sym[TABLE_SIZE], dec_nbits[TABLE_SIZE];

  uint64_t t0 = clock_ns();
  uint64_t acc = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    fill_syms(src, 0x70708090a0b0c0d0ULL + (uint64_t)r * 0x9e3779b97f4a7c15ULL);
    normalize_freq(src, norm);
    build_tans_tables(norm, enc_table, sym_delta_nb, sym_delta_st, dec_sym, dec_nbits, dec_base);
    TansRes res = tans_encode(src, enc_table, sym_delta_nb, sym_delta_st, bit_buf);
    tans_decode(bit_buf, res.nbytes, res.init_state, res.rem_bits, dec_sym, dec_nbits, dec_base,
                dst);
    uint64_t mismatches = 0, bh = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < BLOCK_LEN; i++) {
      if (dst[i] != src[i]) mismatches++;
      bh = (bh ^ (uint64_t)dst[i]) * 0x100000001b3ULL;
    }
    acc = (acc ^ (uint64_t)res.nbytes ^ bh ^ (mismatches << 40)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0058_tans_fse_codec checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(src);
  free(dst);
  free(bit_buf);
  return 0;
}
