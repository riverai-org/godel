#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { NSYMS = 32, TREE_NODES = 64, TOTAL_SYMS = 1200000, STREAM_BYTES = 1048576 };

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

static void build_huffman_code(uint32_t *restrict code_bits,
                               uint32_t *restrict code_len,
                               int32_t *restrict left_ch,
                               int32_t *restrict right_ch,
                               int32_t *restrict sym_at) {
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
  for (size_t i = 0; i < TREE_NODES; i++) {
    left_ch[i] = -1;
    right_ch[i] = -1;
    sym_at[i] = -1;
  }
  size_t next_node = 1;
  for (size_t s = 0; s < NSYMS; s++) {
    uint32_t bits = code_bits[s], ln = code_len[s];
    size_t node = 0;
    for (uint32_t b = 0; b < ln; b++) {
      uint32_t bit = (bits >> (ln - 1 - b)) & 1U;
      if (bit == 0) {
        if (left_ch[node] < 0 && next_node < TREE_NODES) {
          left_ch[node] = (int32_t)next_node++;
        }
        node = (size_t)left_ch[node];
      } else {
        if (right_ch[node] < 0 && next_node < TREE_NODES) {
          right_ch[node] = (int32_t)next_node++;
        }
        node = (size_t)right_ch[node];
      }
    }
    sym_at[node] = (int32_t)s;
  }
}

static uint64_t huffman_decode_naive(const uint8_t *restrict stream,
                                     size_t total_bits,
                                     const int32_t *restrict left_ch,
                                     const int32_t *restrict right_ch,
                                     const int32_t *restrict sym_at) {
  uint64_t h = 0xcbf29ce484222325ULL;
  size_t node = 0;
  for (size_t bit_pos = 0; bit_pos < total_bits; bit_pos++) {
    size_t byte_idx = bit_pos >> 3;
    uint32_t bit_in_byte = 7U - (uint32_t)(bit_pos & 7U);
    uint32_t bit = (stream[byte_idx] >> bit_in_byte) & 1U;
    int32_t nxt = (bit == 0) ? left_ch[node] : right_ch[node];
    if (nxt >= 0 && (size_t)nxt < TREE_NODES) {
      node = (size_t)nxt;
      int32_t sym = sym_at[node];
      if (sym >= 0) {
        h = (h ^ (uint64_t)sym) * 0x100000001b3ULL;
        node = 0;
      }
    } else {
      node = 0;
    }
  }
  return h;
}

int main(void) {
  uint32_t code_bits[NSYMS], code_len[NSYMS];
  int32_t left_ch[TREE_NODES], right_ch[TREE_NODES], sym_at[TREE_NODES];
  build_huffman_code(code_bits, code_len, left_ch, right_ch, sym_at);
  uint8_t *stream = (uint8_t *)calloc(STREAM_BYTES, 1);
  uint64_t rng = 0x15feedface123456ULL;
  size_t total_bits = 0;
  for (size_t i = 0; i < TOTAL_SYMS; i++) {
    rng = splitmix64(rng);
    size_t r = (size_t)(rng & 255ULL);
    size_t sym = (r < 128) ? (r >> 5)
                 : ((r < 192) ? (4 + ((r - 128) >> 4))
                              : ((r < 224) ? (8 + ((r - 192) >> 3))
                                           : ((r < 240) ? (12 + ((r - 224) >> 2))
                                                        : (16 + (r - 240)))));
    uint32_t bits = code_bits[sym], ln = code_len[sym];
    for (uint32_t b = 0; b < ln; b++) {
      uint8_t bit = (uint8_t)((bits >> (ln - 1 - b)) & 1U);
      size_t byte_idx = total_bits >> 3;
      uint32_t bit_in_byte = 7U - (uint32_t)(total_bits & 7U);
      if (byte_idx < STREAM_BYTES) {
        stream[byte_idx] |= (uint8_t)(bit << bit_in_byte);
        total_bits++;
      }
    }
  }
  uint64_t t0 = clock_ns();
  uint64_t h = huffman_decode_naive(stream, total_bits, left_ch, right_ch, sym_at);
  uint64_t t1 = clock_ns();
  printf("RESULT d15_huffman_bitstream_naive checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(stream);
  return 0;
}
