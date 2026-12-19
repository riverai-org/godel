#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
  FILE_LEN = 131072,
  BLK_SIZE = 256,
  NBLOCKS = 512,
  HT_SIZE = 2048,
  HT_MASK = 2047,
  ROUNDS = 16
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

static inline void weak_checksum(const uint8_t *restrict buf, size_t start,
                                 uint32_t *out_a, uint32_t *out_b) {
  uint32_t a = 0, b = 0;
  for (size_t i = 0; i < BLK_SIZE; i++) {
    a = (a + buf[start + i]) & 0xffffU;
    b = (b + a) & 0xffffU;
  }
  *out_a = a;
  *out_b = b;
}

static inline uint64_t strong_hash(const uint8_t *restrict buf, size_t start) {
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < BLK_SIZE; i++) h = (h ^ (uint64_t)buf[start + i]) * 0x100000001b3ULL;
  return h;
}

static void fill_basis_and_target(uint8_t *restrict basis, uint8_t *restrict target,
                                  uint64_t seed0) {
  uint64_t rng = seed0;
  for (size_t i = 0; i < FILE_LEN; i++) {
    rng = splitmix64(rng);
    basis[i] = (uint8_t)(rng & 255ULL);
  }
  size_t p = 0;
  while (p < FILE_LEN) {
    rng = splitmix64(rng);
    if ((rng & 7ULL) < 6 && p + BLK_SIZE <= FILE_LEN) {
      size_t blk = (size_t)(rng >> 4) % NBLOCKS;
      memcpy(target + p, basis + blk * BLK_SIZE, BLK_SIZE);
      p += BLK_SIZE;
    } else {
      size_t ins = (p + 29 <= FILE_LEN) ? 29 : (FILE_LEN - p);
      for (size_t k = 0; k < ins; k++) {
        rng = splitmix64(rng);
        target[p + k] = (uint8_t)(rng & 255ULL);
      }
      p += ins;
    }
  }
}

static void build_signature_index(const uint8_t *restrict basis, uint32_t *restrict ht_weak,
                                  uint16_t *restrict ht_blk, uint64_t *restrict strong) {
  memset(ht_weak, 0xff, HT_SIZE * sizeof(uint32_t));
  memset(ht_blk, 0xff, HT_SIZE * sizeof(uint16_t));
  for (size_t blk = 0; blk < NBLOCKS; blk++) {
    size_t off = blk * BLK_SIZE;
    uint32_t a, b;
    weak_checksum(basis, off, &a, &b);
    uint32_t w = a | (b << 16);
    strong[blk] = strong_hash(basis, off);
    size_t slot = (size_t)((w * 2654435761U) >> 21) & HT_MASK;
    while (ht_blk[slot] != 0xffffU) slot = (slot + 1) & HT_MASK;
    ht_weak[slot] = w;
    ht_blk[slot] = (uint16_t)blk;
  }
}

static size_t rsync_delta(const uint8_t *restrict target, const uint32_t *restrict ht_weak,
                          const uint16_t *restrict ht_blk, const uint64_t *restrict strong,
                          uint8_t *restrict delta, size_t cap) {
  size_t pos = 0, op = 0;
  int have_roll = 0;
  uint32_t a = 0, b = 0;
  while (pos < FILE_LEN && op + 4 <= cap) {
    size_t matched_blk = 0xffff;
    if (pos + BLK_SIZE <= FILE_LEN) {
      if (!have_roll) {
        weak_checksum(target, pos, &a, &b);
        have_roll = 1;
      }
      uint32_t w = a | (b << 16);
      size_t slot = (size_t)((w * 2654435761U) >> 21) & HT_MASK;
      for (size_t p = 0; p < 16; p++) {
        uint16_t blk_u16 = ht_blk[slot];
        if (blk_u16 == 0xffffU) break;
        if (ht_weak[slot] == w) {
          size_t blk = (size_t)blk_u16 % NBLOCKS;
          if (strong_hash(target, pos) == strong[blk]) {
            matched_blk = blk;
            break;
          }
        }
        slot = (slot + 1) & HT_MASK;
      }
    }
    if (matched_blk != 0xffff) {
      delta[op++] = 1;
      delta[op++] = (uint8_t)(matched_blk & 255U);
      delta[op++] = (uint8_t)((matched_blk >> 8) & 255U);
      pos += BLK_SIZE;
      have_roll = 0;
    } else {
      delta[op++] = 0;
      delta[op++] = target[pos];
      if (have_roll && pos + BLK_SIZE < FILE_LEN) {
        uint32_t old_b = target[pos], new_b = target[pos + BLK_SIZE];
        a = (a - old_b + new_b) & 0xffffU;
        b = (b - (uint32_t)BLK_SIZE * old_b + a) & 0xffffU;
      } else {
        have_roll = 0;
      }
      pos++;
    }
  }
  return op;
}

static size_t rsync_patch(const uint8_t *restrict basis, const uint8_t *restrict delta,
                          size_t dlen, uint8_t *restrict dst) {
  size_t ip = 0, op = 0;
  while (ip < dlen && op < FILE_LEN) {
    uint8_t tag = delta[ip];
    if (tag == 0 && ip + 1 < dlen) {
      dst[op++] = delta[ip + 1];
      ip += 2;
    } else if (tag == 1 && ip + 2 < dlen) {
      size_t blk = ((size_t)delta[ip + 1] | ((size_t)delta[ip + 2] << 8)) % NBLOCKS;
      ip += 3;
      size_t n = (op + BLK_SIZE <= FILE_LEN) ? BLK_SIZE : (FILE_LEN - op);
      memcpy(dst + op, basis + blk * BLK_SIZE, n);
      op += n;
    } else {
      ip = dlen;
    }
  }
  return op;
}

int main(void) {
  uint8_t *basis = (uint8_t *)malloc(FILE_LEN);
  uint8_t *target = (uint8_t *)malloc(FILE_LEN);
  uint8_t *dst = (uint8_t *)malloc(FILE_LEN);
  uint8_t *delta = (uint8_t *)malloc(FILE_LEN * 2);
  uint32_t *ht_weak = (uint32_t *)malloc(HT_SIZE * sizeof(uint32_t));
  uint16_t *ht_blk = (uint16_t *)malloc(HT_SIZE * sizeof(uint16_t));
  uint64_t *strong = (uint64_t *)malloc(NBLOCKS * sizeof(uint64_t));

  uint64_t t0 = clock_ns();
  uint64_t acc = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    fill_basis_and_target(basis, target, 0x2525363647475858ULL + (uint64_t)r * 0x9e3779b97f4a7c15ULL);
    build_signature_index(basis, ht_weak, ht_blk, strong);
    size_t dlen = rsync_delta(target, ht_weak, ht_blk, strong, delta, FILE_LEN * 2);
    size_t out_n = rsync_patch(basis, delta, dlen, dst);
    uint64_t mis = 0, bh = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < FILE_LEN; i++) {
      if (dst[i] != target[i]) mis++;
      bh = (bh ^ (uint64_t)dst[i]) * 0x100000001b3ULL;
    }
    acc = (acc ^ (uint64_t)dlen ^ ((uint64_t)out_n << 17) ^ bh ^ (mis << 40)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0066_rsync_rolling_delta checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(basis);
  free(target);
  free(dst);
  free(delta);
  free(ht_weak);
  free(ht_blk);
  free(strong);
  return 0;
}
