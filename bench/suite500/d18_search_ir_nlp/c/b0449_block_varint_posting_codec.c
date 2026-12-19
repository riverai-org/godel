#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N_POSTINGS = 524288, BLOCK_DOCS = 128, N_BLOCKS = 4096, ROUNDS = 4 };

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

static inline uint8_t width_code(uint32_t v) {
  return (v < 256U) ? 0 : (v < 65536U ? 1 : (v < 16777216U ? 2 : 3));
}

static size_t encode_block128(const uint32_t *restrict docs, uint32_t base_doc,
                              uint8_t *restrict tags, uint8_t *restrict payload, size_t p_off) {
  size_t p = p_off;
  uint32_t prev = base_doc;
  for (size_t g = 0; g < 32; g++) {
    size_t i = g * 4;
    uint32_t ds[4] = { docs[i] - prev, docs[i + 1] - docs[i], docs[i + 2] - docs[i + 1], docs[i + 3] - docs[i + 2] };
    prev = docs[i + 3];
    uint8_t cs[4] = { width_code(ds[0]), width_code(ds[1]), width_code(ds[2]), width_code(ds[3]) };
    tags[g] = (uint8_t)(cs[0] | (cs[1] << 2) | (cs[2] << 4) | (cs[3] << 6));
    for (size_t l = 0; l < 4; l++) {
      uint32_t v = ds[l];
      payload[p++] = (uint8_t)(v & 255U);
      if (cs[l] >= 1) payload[p++] = (uint8_t)((v >> 8) & 255U);
      if (cs[l] >= 2) payload[p++] = (uint8_t)((v >> 16) & 255U);
      if (cs[l] == 3) payload[p++] = (uint8_t)((v >> 24) & 255U);
    }
  }
  return p - p_off;
}

static size_t decode_block128(uint32_t base_doc, const uint8_t *restrict tags,
                              const uint8_t *restrict payload, size_t p_off, uint32_t *restrict out) {
  size_t p = p_off;
  uint32_t prev = base_doc;
  for (size_t g = 0; g < 32; g++) {
    uint8_t tag = tags[g];
    size_t i = g * 4;
    for (size_t l = 0; l < 4; l++) {
      uint8_t code = (uint8_t)((tag >> (l * 2)) & 3U);
      uint32_t v = payload[p++];
      if (code >= 1) v |= ((uint32_t)payload[p++] << 8);
      if (code >= 2) v |= ((uint32_t)payload[p++] << 16);
      if (code == 3) v |= ((uint32_t)payload[p++] << 24);
      prev += v;
      out[i + l] = prev;
    }
  }
  return p - p_off;
}

int main(void) {
  uint32_t *docs = (uint32_t *)malloc(N_POSTINGS * sizeof(uint32_t));
  uint64_t rng = 0x8970123456789abcULL;
  uint32_t cur = 7;
  for (size_t i = 0; i < N_POSTINGS; i++) {
    rng = splitmix64(rng);
    uint32_t gap = ((rng & 15ULL) == 0) ? ((uint32_t)((rng >> 8) & 131071ULL) + 1U)
                 : (((rng & 3ULL) == 0) ? ((uint32_t)((rng >> 8) & 2047ULL) + 1U)
                                        : ((uint32_t)((rng >> 8) & 63ULL) + 1U));
    cur += gap;
    docs[i] = cur;
  }
  uint8_t *all_tags = (uint8_t *)malloc(N_BLOCKS * 32);
  size_t *blk_off = (size_t *)malloc(N_BLOCKS * sizeof(size_t));
  uint32_t *blk_max = (uint32_t *)malloc(N_BLOCKS * sizeof(uint32_t));
  uint8_t *payload = (uint8_t *)malloc(N_POSTINGS * 4);
  uint32_t decoded[BLOCK_DOCS];
  uint64_t checksum = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    size_t p_used = 0;
    uint32_t prev_base = 0;
    for (size_t b = 0; b < N_BLOCKS; b++) {
      blk_off[b] = p_used;
      p_used += encode_block128(docs + b * BLOCK_DOCS, prev_base, all_tags + b * 32, payload, p_used);
      prev_base = docs[b * BLOCK_DOCS + BLOCK_DOCS - 1];
      blk_max[b] = prev_base;
    }
    uint64_t dec_hash = p_used;
    uint32_t dec_base = 0;
    for (size_t b = 0; b < N_BLOCKS; b++) {
      decode_block128(dec_base, all_tags + b * 32, payload, blk_off[b], decoded);
      dec_base = blk_max[b];
      uint64_t bx = 0;
      for (size_t k = 0; k < BLOCK_DOCS; k++) bx ^= ((uint64_t)decoded[k] * (k + 1ULL));
      dec_hash = fnv_mix(dec_hash, bx);
    }
    checksum = fnv_mix(checksum, dec_hash);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0449_block_varint_posting_codec checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(payload); free(blk_max); free(blk_off); free(all_tags); free(docs);
  return 0;
}
