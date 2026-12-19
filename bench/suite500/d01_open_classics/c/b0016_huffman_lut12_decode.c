#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum {
  NSYMS = 32, LUT_BITS = 12, LUT_SIZE = 4096,
  TOTAL_SYMS = 4000000, STREAM_BYTES = 3145728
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

static void build_huffman_lut12(uint32_t *restrict code_bits,
                                uint32_t *restrict code_len,
                                uint16_t *restrict lut) {
  for (size_t s = 0; s < NSYMS; s++) {
    code_len[s] = (s < 4) ? 3 : ((s < 8) ? 4 : ((s < 12) ? 5 : ((s < 16) ? 6 : 8)));
  }
  uint32_t code = 0, prev_len = 3;
  for (size_t s = 0; s < NSYMS; s++) {
    uint32_t ln = code_len[s];
    if (ln > prev_len) {
      code <<= (ln - prev_len);
      prev_len = ln;
    }
    code_bits[s] = code++;
  }
  for (size_t s = 0; s < NSYMS; s++) {
    uint32_t bits = code_bits[s], ln = code_len[s];
    uint32_t pad_bits = LUT_BITS - ln;
    size_t base = (size_t)bits << pad_bits;
    size_t span = (size_t)1 << pad_bits;
    uint16_t packed = (uint16_t)((s << 4) | ln);
    for (size_t k = 0; k < span; k++) {
      lut[base + k] = packed;
    }
  }
}

static uint64_t decode_huffman_lut12(const uint8_t *restrict stream,
                                     size_t stream_len,
                                     const uint16_t *restrict lut,
                                     size_t n_syms) {
  size_t limit = stream_len - 8;
  size_t byte_pos = 0;
  uint64_t bitbuf = 0;
  uint32_t bits_avail = 0;
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < n_syms; i++) {
    if (bits_avail < 16 && byte_pos < limit) {
      while (bits_avail <= 56 && byte_pos < limit) {
        bitbuf |= ((uint64_t)stream[byte_pos++] << (56U - bits_avail));
        bits_avail += 8;
      }
    }
    size_t idx = (size_t)((bitbuf >> 52) & 4095ULL);
    uint16_t entry = lut[idx];
    uint64_t sym = (uint64_t)(entry >> 4);
    uint32_t ln = (uint32_t)(entry & 15U);
    h = (h ^ sym) * 0x100000001b3ULL;
    bitbuf <<= ln;
    bits_avail = (bits_avail >= ln) ? (bits_avail - ln) : 0;
  }
  return h;
}

int main(void) {
  uint32_t code_bits[NSYMS], code_len[NSYMS];
  uint16_t lut[LUT_SIZE];
  build_huffman_lut12(code_bits, code_len, lut);
  uint8_t *stream = (uint8_t *)calloc(STREAM_BYTES, 1);
  uint64_t rng = 0x25feedface123456ULL;
  size_t out_byte = 0;
  uint64_t acc_bits = 0;
  uint32_t acc_len = 0;
  for (size_t i = 0; i < TOTAL_SYMS; i++) {
    rng = splitmix64(rng);
    size_t r = (size_t)(rng & 255ULL);
    size_t sym = (r < 128) ? (r >> 5)
                 : ((r < 192) ? (4 + ((r - 128) >> 4))
                              : ((r < 224) ? (8 + ((r - 192) >> 3))
                                           : ((r < 240) ? (12 + ((r - 224) >> 2))
                                                        : (16 + (r - 240)))));
    uint64_t bits = (uint64_t)code_bits[sym];
    uint32_t ln = code_len[sym];
    acc_bits = (acc_bits << ln) | bits;
    acc_len += ln;
    while (acc_len >= 8) {
      acc_len -= 8;
      if (out_byte < STREAM_BYTES) {
        stream[out_byte++] = (uint8_t)((acc_bits >> acc_len) & 255ULL);
      }
    }
  }
  if (acc_len > 0 && acc_len < 8 && out_byte < STREAM_BYTES) {
    stream[out_byte] = (uint8_t)((acc_bits << (8U - acc_len)) & 255ULL);
  }
  uint64_t t0 = clock_ns();
  uint64_t h = decode_huffman_lut12(stream, STREAM_BYTES, lut, TOTAL_SYMS);
  uint64_t t1 = clock_ns();
  printf("RESULT b0016_huffman_lut12_decode checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(stream);
  return 0;
}
