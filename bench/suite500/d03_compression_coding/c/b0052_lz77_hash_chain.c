#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum {
  BLOCK_LEN = 65536,
  ROUNDS = 10,
  HASH_SIZE = 16384,
  HASH_MASK = 16383,
  WIN_SIZE = 32768,
  WIN_MASK = 32767,
  MAX_CHAIN = 16,
  MIN_MATCH = 4,
  MAX_MATCH = 258
};

#define NIL_POS 0xffffffffU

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

static inline size_t hash4(const uint8_t *restrict src, size_t pos) {
  uint32_t v = (uint32_t)src[pos] | ((uint32_t)src[pos + 1] << 8) |
               ((uint32_t)src[pos + 2] << 16) | ((uint32_t)src[pos + 3] << 24);
  return (size_t)((v * 2654435761U) >> 18) & HASH_MASK;
}

static void fill_input(uint8_t *restrict dst, uint64_t seed0) {
  uint64_t rng = seed0;
  uint8_t phrase[64];
  for (size_t i = 0; i < 64; i++) {
    rng = splitmix64(rng);
    phrase[i] = (uint8_t)((rng & 63ULL) + 48ULL);
  }
  size_t pos = 0;
  while (pos < BLOCK_LEN) {
    rng = splitmix64(rng);
    uint64_t mode = rng & 7ULL;
    if (mode < 5 && pos + 16 <= BLOCK_LEN) {
      size_t off = (size_t)((rng >> 8) & 47ULL);
      size_t len = (size_t)((rng >> 16) & 11ULL) + 5;
      for (size_t k = 0; k < len; k++) {
        if (pos + k < BLOCK_LEN) dst[pos + k] = phrase[(off + k) & 63];
      }
      pos += len;
    } else if (mode == 5 && pos >= 64 && pos + 12 <= BLOCK_LEN) {
      size_t back = (size_t)((rng >> 8) & 511ULL) + 8;
      size_t src_p = (back <= pos) ? (pos - back) : 0;
      size_t len = (size_t)((rng >> 20) & 7ULL) + 5;
      for (size_t k = 0; k < len; k++) {
        if (pos + k < BLOCK_LEN) dst[pos + k] = dst[src_p + k];
      }
      pos += len;
    } else {
      dst[pos++] = (uint8_t)((rng >> 8) & 255ULL);
    }
  }
}

static size_t lz77_compress(const uint8_t *restrict src, uint8_t *restrict out,
                            size_t out_cap, uint32_t *restrict head,
                            uint32_t *restrict prev) {
  for (size_t i = 0; i < HASH_SIZE; i++) head[i] = NIL_POS;
  for (size_t i = 0; i < WIN_SIZE; i++) prev[i] = NIL_POS;
  size_t op = 0, pos = 0;
  const size_t limit = BLOCK_LEN - MIN_MATCH;
  while (pos < BLOCK_LEN) {
    size_t best_len = 0, best_dist = 0;
    if (pos <= limit) {
      size_t h = hash4(src, pos);
      uint32_t cand = head[h];
      prev[pos & WIN_MASK] = cand;
      head[h] = (uint32_t)pos;
      size_t max_len = (BLOCK_LEN - pos < MAX_MATCH) ? (BLOCK_LEN - pos) : MAX_MATCH;
      size_t steps = 0;
      while (cand != NIL_POS && steps < MAX_CHAIN) {
        size_t cpos = (size_t)cand;
        if (cpos < pos && pos - cpos <= WIN_SIZE) {
          size_t dist = pos - cpos;
          if (src[cpos] == src[pos] && src[cpos + 1] == src[pos + 1]) {
            size_t mlen = 2;
            while (mlen < max_len && src[cpos + mlen] == src[pos + mlen]) mlen++;
            if (mlen > best_len) {
              best_len = mlen;
              best_dist = dist;
              if (best_len == max_len) steps = MAX_CHAIN;
            }
          }
          uint32_t nxt = prev[cpos & WIN_MASK];
          cand = (nxt == NIL_POS || (size_t)nxt >= cpos) ? NIL_POS : nxt;
        } else {
          cand = NIL_POS;
        }
        if (steps < MAX_CHAIN) steps++;
      }
    }
    if (best_len >= MIN_MATCH && op + 4 <= out_cap) {
      out[op] = 1;
      out[op + 1] = (uint8_t)(best_len - MIN_MATCH);
      out[op + 2] = (uint8_t)(best_dist & 255U);
      out[op + 3] = (uint8_t)((best_dist >> 8) & 255U);
      op += 4;
      size_t end_p = pos + best_len;
      for (size_t p = pos + 1; p < end_p; p++) {
        if (p <= limit) {
          size_t h2 = hash4(src, p);
          prev[p & WIN_MASK] = head[h2];
          head[h2] = (uint32_t)p;
        }
      }
      pos = end_p;
    } else if (op + 2 <= out_cap) {
      out[op] = 0;
      out[op + 1] = src[pos];
      op += 2;
      pos++;
    } else {
      pos = BLOCK_LEN;
    }
  }
  return op;
}

static size_t lz77_decompress(const uint8_t *restrict comp, size_t comp_len,
                              uint8_t *restrict dst) {
  size_t ip = 0, op = 0;
  while (ip < comp_len && op < BLOCK_LEN) {
    uint8_t tag = comp[ip];
    if (tag == 0) {
      if (ip + 1 < comp_len) {
        dst[op++] = comp[ip + 1];
        ip += 2;
      } else {
        ip = comp_len;
      }
    } else if (ip + 3 < comp_len) {
      size_t mlen = (size_t)comp[ip + 1] + MIN_MATCH;
      size_t dist = (size_t)comp[ip + 2] | ((size_t)comp[ip + 3] << 8);
      ip += 4;
      if (dist > 0 && dist <= op) {
        for (size_t k = 0; k < mlen && op < BLOCK_LEN; k++) {
          dst[op] = dst[op - dist];
          op++;
        }
      }
    } else {
      ip = comp_len;
    }
  }
  return op;
}

int main(void) {
  uint8_t *src = (uint8_t *)malloc(BLOCK_LEN);
  uint8_t *comp = (uint8_t *)malloc(BLOCK_LEN * 2);
  uint8_t *dst = (uint8_t *)malloc(BLOCK_LEN);
  uint32_t *head = (uint32_t *)malloc(HASH_SIZE * sizeof(uint32_t));
  uint32_t *prev = (uint32_t *)malloc(WIN_SIZE * sizeof(uint32_t));

  uint64_t t0 = clock_ns();
  uint64_t acc = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    fill_input(src, 0x1010203040506070ULL + (uint64_t)r * 0x9e3779b97f4a7c15ULL);
    size_t clen = lz77_compress(src, comp, BLOCK_LEN * 2, head, prev);
    size_t dlen = lz77_decompress(comp, clen, dst);
    uint64_t mismatches = 0;
    uint64_t bh = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < BLOCK_LEN; i++) {
      if (dst[i] != src[i]) mismatches++;
      bh = (bh ^ (uint64_t)dst[i]) * 0x100000001b3ULL;
    }
    acc = (acc ^ (uint64_t)clen ^ ((uint64_t)dlen << 17) ^ bh ^ (mismatches << 40)) *
          0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0052_lz77_hash_chain checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(src);
  free(comp);
  free(dst);
  free(head);
  free(prev);
  return 0;
}
