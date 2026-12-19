#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
  STREAM_LEN = 8388608,
  WIN_SHORT = 32,
  WIN_LONG = 64,
  MIN_CHUNK = 256,
  MAX_CHUNK = 4096,
  HT_SIZE = 16384,
  HT_MASK = 16383
};
static const uint64_t MASK_SHORT = 0x3ffULL;
static const uint64_t MASK_LONG = 0x1ffULL;
static const uint64_t BASE_A = 257ULL;
static const uint64_t BASE_B = 65599ULL;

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

typedef struct {
  uint64_t keys[HT_SIZE];
  uint32_t lens[HT_SIZE];
  uint32_t hits[HT_SIZE];
} ChunkTable;

static inline bool tbl_insert(ChunkTable *restrict t, uint64_t key, uint32_t clen) {
  if (key == 0) key = 1;
  size_t slot = (size_t)splitmix64(key) & HT_MASK;
  for (size_t p = 0; p < 64; p++) {
    uint64_t cur = t->keys[slot];
    if (cur == 0) {
      t->keys[slot] = key;
      t->lens[slot] = clen;
      t->hits[slot] = 1;
      return false;
    }
    if (cur == key && t->lens[slot] == clen) {
      t->hits[slot]++;
      return true;
    }
    slot = (slot + 1) & HT_MASK;
  }
  return false;
}

int main(void) {
  uint8_t *buf = (uint8_t *)malloc(STREAM_LEN);
  uint64_t rng = 0x8701234567890abcULL;
  size_t seed_block = 524288;
  for (size_t i = 0; i < seed_block; i++) { rng = splitmix64(rng); buf[i] = (uint8_t)(rng & 255ULL); }
  size_t pos = seed_block, blk_id = 0;
  while (pos < STREAM_LEN) {
    rng = splitmix64(rng);
    size_t rem = STREAM_LEN - pos;
    size_t blen = (rem < 2048) ? rem : 2048;
    if ((blk_id & 3) == 0) {
      for (size_t k = 0; k < blen; k++) { rng = splitmix64(rng); buf[pos + k] = (uint8_t)(rng & 255ULL); }
    } else {
      size_t src = ((size_t)rng % (seed_block - blen)) & 0x7ffffU;
      memcpy(buf + pos, buf + src, blen);
      buf[pos + 17] ^= 0x5aU;
    }
    pos += blen;
    blk_id++;
  }

  ChunkTable *tbl = (ChunkTable *)calloc(1, sizeof(ChunkTable));
  uint64_t pow_s = 1, pow_l = 1;
  for (size_t i = 0; i < WIN_SHORT; i++) pow_s *= BASE_A;
  for (size_t i = 0; i < WIN_LONG; i++) pow_l *= BASE_B;

  uint64_t t0 = clock_ns();
  pos = 0;
  uint64_t n_chunks = 0, saved_bytes = 0, digest = 0xcbf29ce484222325ULL;
  while (pos < STREAM_LEN) {
    size_t max_end = (pos + MAX_CHUNK < STREAM_LEN) ? (pos + MAX_CHUNK) : STREAM_LEN;
    uint64_t h_short = 0, h_long = 0, content_h = 0xcbf29ce484222325ULL;
    size_t cur = pos, end_pos = max_end;
    while (cur < max_end) {
      uint64_t b = buf[cur];
      size_t rel = cur - pos;
      content_h = fnv_mix(content_h, b);
      h_short = h_short * BASE_A + b;
      if (rel >= WIN_SHORT) h_short -= (uint64_t)buf[cur - WIN_SHORT] * pow_s;
      h_long = h_long * BASE_B + b;
      if (rel >= WIN_LONG) h_long -= (uint64_t)buf[cur - WIN_LONG] * pow_l;
      cur++;
      if (rel + 1 >= MIN_CHUNK) {
        if ((h_short & MASK_SHORT) == 0 || (rel >= 1024 && (h_long & MASK_LONG) == 0)) {
          end_pos = cur;
          break;
        }
      }
    }
    size_t clen = end_pos - pos;
    n_chunks++;
    if (tbl_insert(tbl, content_h, (uint32_t)clen)) saved_bytes += clen;
    digest = fnv_mix(digest, (uint64_t)clen ^ (content_h & 0xffffffffULL));
    pos = end_pos;
  }
  uint64_t checksum = fnv_mix(fnv_mix(digest, n_chunks), saved_bytes);
  uint64_t t1 = clock_ns();
  printf("RESULT b0435_rabin_karp_chunk_dedup checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(tbl); free(buf);
  return 0;
}
