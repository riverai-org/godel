#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
  BLOCK_LEN = 65536,
  ROUNDS = 16,
  DICT_WORDS = 256,
  WORD_LEN = 6,
  DICT_HASH_SIZE = 1024,
  DICT_HASH_MASK = 1023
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

static void build_static_dict(uint8_t *restrict words, uint16_t *restrict dhash,
                              uint8_t *restrict ctx_lut) {
  uint64_t rng = 0x23456789abcdef01ULL;
  memset(dhash, 0xff, DICT_HASH_SIZE * sizeof(uint16_t));
  for (size_t w = 0; w < DICT_WORDS; w++) {
    size_t base = w * WORD_LEN;
    for (size_t k = 0; k < WORD_LEN; k++) {
      rng = splitmix64(rng);
      words[base + k] = (uint8_t)(97ULL + (rng % 26ULL));
    }
    uint32_t key = (uint32_t)words[base] | ((uint32_t)words[base + 1] << 8) |
                   ((uint32_t)words[base + 2] << 16) | ((uint32_t)words[base + 3] << 24);
    size_t slot = (size_t)((key * 2654435761U) >> 22) & DICT_HASH_MASK;
    while (dhash[slot] != 0xffffU) slot = (slot + 1) & DICT_HASH_MASK;
    dhash[slot] = (uint16_t)w;
  }
  for (size_t c = 0; c < 256; c++) {
    ctx_lut[c] = (c == 32) ? 0 : ((c >= 97 && c <= 122) ? 1 : ((c >= 65 && c <= 90) ? 2 : 3));
    ctx_lut[256 + c] = (uint8_t)((c >> 4) & 15U);
  }
}

static void fill_web_doc(uint8_t *restrict dst, const uint8_t *restrict words, uint64_t seed0) {
  uint64_t rng = seed0;
  size_t p = 0;
  while (p < BLOCK_LEN) {
    rng = splitmix64(rng);
    uint64_t mode = rng & 7ULL;
    if (mode < 5 && p + WORD_LEN + 2 <= BLOCK_LEN) {
      size_t wid = (size_t)((rng >> 4) & 255ULL);
      size_t xform = (size_t)((rng >> 12) & 3ULL);
      size_t base = wid * WORD_LEN;
      if (xform == 3) dst[p++] = 32;
      for (size_t k = 0; k < WORD_LEN; k++) {
        uint8_t ch = words[base + k];
        if (xform == 1 && k == 0) ch = (uint8_t)(ch - 32);
        dst[p + k] = ch;
      }
      p += WORD_LEN;
      if (xform == 2) dst[p++] = 32;
    } else if (mode == 5 && p >= 32 && p + 10 <= BLOCK_LEN) {
      size_t back = (size_t)((rng >> 4) & 31ULL) + 6;
      size_t sp = p - back;
      for (size_t k = 0; k < 8; k++) dst[p + k] = dst[sp + k];
      p += 8;
    } else {
      dst[p++] = (uint8_t)(32ULL + ((rng >> 8) % 90ULL));
    }
  }
}

static inline int lookup_dict_word(const uint8_t *restrict src, size_t pos,
                                   const uint8_t *restrict words, const uint16_t *restrict dhash,
                                   size_t *out_wid, size_t *out_xf) {
  uint8_t c0 = src[pos];
  uint8_t lower0 = (c0 >= 65 && c0 <= 90) ? (uint8_t)(c0 + 32) : c0;
  uint32_t key = (uint32_t)lower0 | ((uint32_t)src[pos + 1] << 8) |
                 ((uint32_t)src[pos + 2] << 16) | ((uint32_t)src[pos + 3] << 24);
  size_t slot = (size_t)((key * 2654435761U) >> 22) & DICT_HASH_MASK;
  for (size_t p = 0; p < 16; p++) {
    uint16_t e = dhash[slot];
    if (e == 0xffffU) return 0;
    size_t wid = (size_t)e & 255U;
    size_t base = wid * WORD_LEN;
    if (words[base] == lower0 && words[base + 1] == src[pos + 1] &&
        words[base + 2] == src[pos + 2] && words[base + 3] == src[pos + 3] &&
        words[base + 4] == src[pos + 4] && words[base + 5] == src[pos + 5]) {
      *out_wid = wid;
      *out_xf = (c0 >= 65 && c0 <= 90) ? 1 : ((pos + WORD_LEN < BLOCK_LEN && src[pos + WORD_LEN] == 32) ? 2 : 0);
      return 1;
    }
    slot = (slot + 1) & DICT_HASH_MASK;
  }
  return 0;
}

static size_t brotli_encode(const uint8_t *restrict src, const uint8_t *restrict words,
                            const uint16_t *restrict dhash, const uint8_t *restrict ctx_lut,
                            uint8_t *restrict out, size_t cap) {
  uint8_t ctx_pred[64];
  memset(ctx_pred, 32, sizeof(ctx_pred));
  size_t dist_ring[4] = {4, 11, 15, 16}, ring_i = 0, pos = 0, op = 0;

  while (pos < BLOCK_LEN && op + 4 <= cap) {
    int matched = 0;
    if (pos + WORD_LEN <= BLOCK_LEN) {
      size_t wid = 0, xf = 0;
      if (lookup_dict_word(src, pos, words, dhash, &wid, &xf)) {
        out[op++] = (uint8_t)(0x80U | xf);
        out[op++] = (uint8_t)wid;
        pos += WORD_LEN + ((xf == 2) ? 1 : 0);
        matched = 1;
      }
    }
    if (!matched && pos >= 6 && pos + 8 <= BLOCK_LEN) {
      for (size_t k = 0; k < 4; k++) {
        size_t d = dist_ring[(ring_i + 3 - k) & 3];
        if (d > 0 && d <= pos && src[pos - d] == src[pos] && src[pos - d + 1] == src[pos + 1] &&
            src[pos - d + 2] == src[pos + 2] && src[pos - d + 3] == src[pos + 3]) {
          size_t l = 4;
          size_t lim = (BLOCK_LEN - pos < 35) ? (BLOCK_LEN - pos) : 35;
          while (l < lim && src[pos - d + l] == src[pos + l]) l++;
          out[op++] = (uint8_t)(0x40U | (k << 5) | ((l - 4) & 31U));
          pos += l;
          matched = 1;
          break;
        }
      }
    }
    if (!matched) {
      size_t p1 = (pos >= 1) ? src[pos - 1] : 32;
      size_t p2 = (pos >= 2) ? src[pos - 2] : 32;
      size_t ctx = (((size_t)ctx_lut[p1] << 4) | (size_t)ctx_lut[256 + p2]) & 63U;
      uint8_t cur = src[pos], pred = ctx_pred[ctx];
      ctx_pred[ctx] = cur;
      if (cur == pred) {
        out[op++] = 0x20;
      } else {
        out[op++] = 0x00;
        out[op++] = (uint8_t)(cur ^ pred);
      }
      if (pos >= 8) {
        dist_ring[ring_i & 3] = (pos & 31) + 6;
        ring_i++;
      }
      pos++;
    }
  }
  return op;
}

static size_t brotli_decode(const uint8_t *restrict comp, size_t clen,
                            const uint8_t *restrict words, const uint8_t *restrict ctx_lut,
                            uint8_t *restrict dst) {
  uint8_t ctx_pred[64];
  memset(ctx_pred, 32, sizeof(ctx_pred));
  size_t dist_ring[4] = {4, 11, 15, 16}, ring_i = 0, ip = 0, op = 0;

  while (ip < clen && op < BLOCK_LEN) {
    size_t tok = comp[ip++];
    if ((tok & 0x80U) && ip < clen) {
      size_t xf = tok & 3U, wid = comp[ip++];
      size_t base = wid * WORD_LEN;
      for (size_t k = 0; k < WORD_LEN && op < BLOCK_LEN; k++) {
        uint8_t ch = words[base + k];
        if (xf == 1 && k == 0) ch = (uint8_t)(ch - 32);
        dst[op++] = ch;
      }
      if (xf == 2 && op < BLOCK_LEN) dst[op++] = 32;
    } else if (tok & 0x40U) {
      size_t k = (tok >> 5) & 1U, ln = (tok & 31U) + 4;
      size_t d = dist_ring[(ring_i + 3 - k) & 3];
      for (size_t j = 0; j < ln && op < BLOCK_LEN && d > 0 && d <= op; j++) {
        dst[op] = dst[op - d];
        op++;
      }
    } else {
      size_t p1 = (op >= 1) ? dst[op - 1] : 32;
      size_t p2 = (op >= 2) ? dst[op - 2] : 32;
      size_t ctx = (((size_t)ctx_lut[p1] << 4) | (size_t)ctx_lut[256 + p2]) & 63U;
      uint8_t pred = ctx_pred[ctx];
      uint8_t cur = ((tok & 0x20U) == 0 && ip < clen) ? (uint8_t)(pred ^ comp[ip++]) : pred;
      ctx_pred[ctx] = cur;
      dst[op] = cur;
      if (op >= 8) {
        dist_ring[ring_i & 3] = (op & 31) + 6;
        ring_i++;
      }
      op++;
    }
  }
  return op;
}

int main(void) {
  uint8_t words[DICT_WORDS * WORD_LEN], ctx_lut[512];
  uint16_t dhash[DICT_HASH_SIZE];
  build_static_dict(words, dhash, ctx_lut);
  uint8_t *src = (uint8_t *)malloc(BLOCK_LEN);
  uint8_t *comp = (uint8_t *)malloc(BLOCK_LEN * 2);
  uint8_t *dst = (uint8_t *)malloc(BLOCK_LEN);

  uint64_t t0 = clock_ns();
  uint64_t acc = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    fill_web_doc(src, words, 0x2323343445455656ULL + (uint64_t)r * 0x9e3779b97f4a7c15ULL);
    size_t clen = brotli_encode(src, words, dhash, ctx_lut, comp, BLOCK_LEN * 2);
    size_t dlen = brotli_decode(comp, clen, words, ctx_lut, dst);
    uint64_t mis = 0, bh = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < BLOCK_LEN; i++) {
      if (dst[i] != src[i]) mis++;
      bh = (bh ^ (uint64_t)dst[i]) * 0x100000001b3ULL;
    }
    acc = (acc ^ (uint64_t)clen ^ ((uint64_t)dlen << 17) ^ bh ^ (mis << 40)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0064_brotli_dict_context checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(src);
  free(comp);
  free(dst);
  return 0;
}
