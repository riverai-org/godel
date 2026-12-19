#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
  BLOCK_LEN = 65536,
  ROUNDS = 10,
  RING_N = 4096,
  RING_MASK = 4095,
  MAX_F = 18,
  THRESHOLD = 2,
  HT_SIZE = 4096,
  HT_MASK = 4095,
  MAX_PROBES = 12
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

static inline size_t hash3(uint8_t a, uint8_t b, uint8_t c) {
  uint32_t v = (uint32_t)a | ((uint32_t)b << 8) | ((uint32_t)c << 16);
  return (size_t)((v * 0x1e35a7bdU) >> 20) & HT_MASK;
}

static void fill_text_block(uint8_t *restrict dst, uint64_t seed0) {
  uint64_t rng = seed0;
  uint8_t vocab[128];
  for (size_t i = 0; i < 128; i++) {
    rng = splitmix64(rng);
    vocab[i] = (uint8_t)((rng & 31ULL) + 97ULL);
  }
  size_t p = 0;
  while (p < BLOCK_LEN) {
    rng = splitmix64(rng);
    if ((rng & 3ULL) != 0 && p + 12 <= BLOCK_LEN) {
      size_t off = (size_t)((rng >> 4) & 95ULL);
      size_t ln = (size_t)((rng >> 12) & 7ULL) + 4;
      for (size_t k = 0; k < ln; k++) {
        if (p + k < BLOCK_LEN) dst[p + k] = vocab[(off + k) & 127];
      }
      p += ln;
    } else {
      dst[p++] = (uint8_t)((rng >> 8) & 127ULL);
    }
  }
}

static size_t lzss_encode(const uint8_t *restrict src, uint8_t *restrict out,
                          size_t out_cap, uint8_t *restrict ring,
                          uint32_t *restrict head, uint32_t *restrict link) {
  memset(ring, 32, RING_N);
  for (size_t i = 0; i < RING_N; i++) link[i] = 0xffffffffU;
  for (size_t i = 0; i < HT_SIZE; i++) head[i] = 0xffffffffU;

  size_t rpos = RING_N - MAX_F;
  size_t op = 1, pos = 0, flag_pos = 0;
  uint8_t flags = 0;
  uint32_t bit = 0;

  while (pos < BLOCK_LEN) {
    size_t best_len = 0, best_ring = 0;
    size_t max_m = (BLOCK_LEN - pos < MAX_F) ? (BLOCK_LEN - pos) : MAX_F;
    if (max_m >= THRESHOLD + 1) {
      size_t h = hash3(src[pos], src[pos + 1], src[pos + 2]);
      uint32_t cand = head[h];
      size_t probes = 0;
      while (cand != 0xffffffffU && probes < MAX_PROBES) {
        size_t cpos = (size_t)cand;
        if (cpos < pos && pos - cpos < RING_N - MAX_F) {
          size_t m = 0;
          while (m < max_m && src[cpos + m] == src[pos + m]) m++;
          if (m > best_len) {
            best_len = m;
            best_ring = (RING_N - MAX_F + cpos) & RING_MASK;
            if (best_len == max_m) probes = MAX_PROBES;
          }
          uint32_t nxt = link[cpos & RING_MASK];
          cand = (nxt == 0xffffffffU || (size_t)nxt >= cpos) ? 0xffffffffU : nxt;
        } else {
          cand = 0xffffffffU;
        }
        if (probes < MAX_PROBES) probes++;
      }
    }

    if (best_len > THRESHOLD && op + 2 <= out_cap) {
      out[op] = (uint8_t)(best_ring & 255U);
      out[op + 1] = (uint8_t)(((best_ring >> 4) & 0xf0U) | ((best_len - (THRESHOLD + 1)) & 15U));
      op += 2;
      for (size_t k = 0; k < best_len; k++) {
        size_t p = pos + k;
        if (p + 2 < BLOCK_LEN) {
          size_t hh = hash3(src[p], src[p + 1], src[p + 2]);
          link[p & RING_MASK] = head[hh];
          head[hh] = (uint32_t)p;
        }
        ring[rpos] = src[p];
        rpos = (rpos + 1) & RING_MASK;
      }
      pos += best_len;
    } else if (op + 1 <= out_cap) {
      flags |= (uint8_t)(1U << (bit & 7U));
      out[op++] = src[pos];
      if (pos + 2 < BLOCK_LEN) {
        size_t hh = hash3(src[pos], src[pos + 1], src[pos + 2]);
        link[pos & RING_MASK] = head[hh];
        head[hh] = (uint32_t)pos;
      }
      ring[rpos] = src[pos];
      rpos = (rpos + 1) & RING_MASK;
      pos++;
    } else {
      pos = BLOCK_LEN;
    }

    bit++;
    if (bit == 8) {
      out[flag_pos] = flags;
      flags = 0;
      bit = 0;
      if (pos < BLOCK_LEN && op < out_cap) {
        flag_pos = op++;
      }
    }
  }
  if (bit > 0) out[flag_pos] = flags;
  return op;
}

static size_t lzss_decode(const uint8_t *restrict comp, size_t comp_len,
                          uint8_t *restrict dst, uint8_t *restrict ring) {
  memset(ring, 32, RING_N);
  size_t rpos = RING_N - MAX_F;
  size_t ip = 0, op = 0;
  uint32_t flags = 0;
  while (ip < comp_len && op < BLOCK_LEN) {
    flags >>= 1;
    if ((flags & 256U) == 0) {
      flags = (uint32_t)comp[ip++] | 0xff00U;
    }
    if (ip >= comp_len) break;
    if (flags & 1U) {
      uint8_t c = comp[ip++];
      dst[op++] = c;
      ring[rpos] = c;
      rpos = (rpos + 1) & RING_MASK;
    } else if (ip + 1 < comp_len) {
      size_t lo = (size_t)comp[ip];
      size_t hi = (size_t)comp[ip + 1];
      ip += 2;
      size_t idx = lo | ((hi & 0xf0U) << 4);
      size_t ln = (hi & 15U) + THRESHOLD + 1;
      for (size_t k = 0; k < ln && op < BLOCK_LEN; k++) {
        uint8_t c = ring[(idx + k) & RING_MASK];
        dst[op++] = c;
        ring[rpos] = c;
        rpos = (rpos + 1) & RING_MASK;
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
  uint8_t *ring = (uint8_t *)malloc(RING_N);
  uint32_t *head = (uint32_t *)malloc(HT_SIZE * sizeof(uint32_t));
  uint32_t *link = (uint32_t *)malloc(RING_N * sizeof(uint32_t));

  uint64_t t0 = clock_ns();
  uint64_t acc = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    fill_text_block(src, 0x2020304050607080ULL + (uint64_t)r * 0x9e3779b97f4a7c15ULL);
    size_t clen = lzss_encode(src, comp, BLOCK_LEN * 2, ring, head, link);
    size_t dlen = lzss_decode(comp, clen, dst, ring);
    uint64_t mismatches = 0;
    uint64_t bh = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < BLOCK_LEN; i++) {
      if (dst[i] != src[i]) mismatches++;
      bh = (bh ^ (uint64_t)dst[i]) * 0x100000001b3ULL;
    }
    acc = (acc ^ (uint64_t)clen ^ ((uint64_t)dlen << 19) ^ bh ^ (mismatches << 40)) *
          0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0053_lzss_ring_buffer checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(src);
  free(comp);
  free(dst);
  free(ring);
  free(head);
  free(link);
  return 0;
}
