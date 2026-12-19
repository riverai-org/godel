#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
  BLOCK_LEN = 131072,
  ROUNDS = 24,
  HT_SIZE = 4096,
  HT_MASK = 4095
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

static inline uint32_t read_u32(const uint8_t *restrict buf, size_t p) {
  uint32_t v;
  memcpy(&v, buf + p, 4);
  return v;
}

static inline size_t snappy_hash(uint32_t v) {
  return (size_t)((v * 0x1e35a7bdU) >> 20) & HT_MASK;
}

static void fill_payload(uint8_t *restrict dst, uint64_t seed0) {
  uint64_t rng = seed0;
  uint8_t dict[192];
  for (size_t i = 0; i < 192; i++) {
    rng = splitmix64(rng);
    dict[i] = (uint8_t)((rng & 63ULL) + 40ULL);
  }
  size_t p = 0;
  while (p < BLOCK_LEN) {
    rng = splitmix64(rng);
    if ((rng & 7ULL) < 5 && p + 24 <= BLOCK_LEN) {
      size_t off = (size_t)((rng >> 4) & 127ULL);
      size_t ln = (size_t)((rng >> 12) & 15ULL) + 5;
      for (size_t k = 0; k < ln; k++) {
        if (p + k < BLOCK_LEN) dst[p + k] = dict[off + k];
      }
      p += ln;
    } else {
      dst[p++] = (uint8_t)((rng >> 8) & 255ULL);
    }
  }
}

static size_t emit_literal(const uint8_t *restrict src, size_t start, size_t len,
                           uint8_t *restrict out, size_t out_cap, size_t op) {
  if (len == 0 || op + len + 4 > out_cap) return op;
  size_t n = len - 1;
  if (n < 60) {
    out[op++] = (uint8_t)(n << 2);
  } else if (n < 256) {
    out[op++] = (uint8_t)(60U << 2);
    out[op++] = (uint8_t)n;
  } else {
    out[op++] = (uint8_t)(61U << 2);
    out[op++] = (uint8_t)(n & 255U);
    out[op++] = (uint8_t)((n >> 8) & 255U);
  }
  memcpy(out + op, src + start, len);
  return op + len;
}

static size_t emit_copy(size_t dist, size_t rem, uint8_t *restrict out,
                        size_t out_cap, size_t op) {
  while (rem > 0 && op + 3 <= out_cap) {
    size_t chunk = (rem > 64) ? 64 : rem;
    if (chunk <= 11 && dist < 2048) {
      out[op++] = (uint8_t)(1U | ((chunk - 4) << 2) | (((dist >> 8) & 7U) << 5));
      out[op++] = (uint8_t)(dist & 255U);
    } else {
      out[op++] = (uint8_t)(2U | ((chunk - 1) << 2));
      out[op++] = (uint8_t)(dist & 255U);
      out[op++] = (uint8_t)((dist >> 8) & 255U);
    }
    rem -= chunk;
  }
  return op;
}

static size_t snappy_compress(const uint8_t *restrict src, uint8_t *restrict out,
                              size_t out_cap, uint32_t *restrict ht) {
  memset(ht, 0, HT_SIZE * sizeof(uint32_t));
  size_t op = 0;
  size_t v = BLOCK_LEN;
  while (v >= 128) {
    out[op++] = (uint8_t)((v & 127U) | 128U);
    v >>= 7;
  }
  out[op++] = (uint8_t)v;

  const size_t limit = BLOCK_LEN - 15;
  size_t anchor = 0, ip = 1;
  ht[snappy_hash(read_u32(src, 0))] = 0;

  while (ip < limit) {
    size_t skip = 32, ref_p = 0;
    int found = 0;
    while (ip < limit) {
      uint32_t cur = read_u32(src, ip);
      size_t h = snappy_hash(cur);
      ref_p = (size_t)ht[h];
      ht[h] = (uint32_t)ip;
      if (ref_p < ip && ip - ref_p <= 65535 && read_u32(src, ref_p) == cur) {
        found = 1;
        break;
      }
      size_t step = skip >> 5;
      skip++;
      ip = (ip + step < limit) ? (ip + step) : limit;
    }
    if (!found) break;

    op = emit_literal(src, anchor, ip - anchor, out, out_cap, op);
    size_t mlen = 4;
    while (ip + mlen < BLOCK_LEN && src[ref_p + mlen] == src[ip + mlen]) mlen++;
    op = emit_copy(ip - ref_p, mlen, out, out_cap, op);
    ip += mlen;
    anchor = ip;
    if (ip >= limit) break;
    ht[snappy_hash(read_u32(src, ip - 1))] = (uint32_t)(ip - 1);
  }
  if (anchor < BLOCK_LEN) {
    op = emit_literal(src, anchor, BLOCK_LEN - anchor, out, out_cap, op);
  }
  return op;
}

static size_t snappy_decompress(const uint8_t *restrict comp, size_t comp_len,
                                uint8_t *restrict dst) {
  size_t ip = 0, expected = 0;
  uint32_t shift = 0;
  while (ip < comp_len && shift < 28) {
    size_t b = (size_t)comp[ip++];
    expected |= (b & 127U) << shift;
    if ((b & 128U) == 0) break;
    shift += 7;
  }
  size_t target = (expected <= BLOCK_LEN) ? expected : BLOCK_LEN;
  size_t op = 0;
  while (ip < comp_len && op < target) {
    size_t tag = (size_t)comp[ip++];
    size_t kind = tag & 3U;
    if (kind == 0) {
      size_t ln = (tag >> 2) + 1;
      if (ln > 60) {
        size_t extra = ln - 60, n = 0;
        for (size_t e = 0; e < extra && ip < comp_len; e++) {
          n |= (size_t)comp[ip++] << (e * 8);
        }
        ln = n + 1;
      }
      for (size_t k = 0; k < ln && ip < comp_len && op < target; k++) {
        dst[op++] = comp[ip++];
      }
    } else if (kind == 1 && ip < comp_len) {
      size_t ln = ((tag >> 2) & 7U) + 4;
      size_t dist = (((tag >> 5) & 7U) << 8) | (size_t)comp[ip++];
      if (dist > 0 && dist <= op) {
        for (size_t k = 0; k < ln && op < target; k++) {
          dst[op] = dst[op - dist];
          op++;
        }
      }
    } else if (kind == 2 && ip + 1 < comp_len) {
      size_t ln = (tag >> 2) + 1;
      size_t dist = (size_t)comp[ip] | ((size_t)comp[ip + 1] << 8);
      ip += 2;
      if (dist > 0 && dist <= op) {
        for (size_t k = 0; k < ln && op < target; k++) {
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
  uint8_t *comp = (uint8_t *)malloc(BLOCK_LEN + 8192);
  uint8_t *dst = (uint8_t *)malloc(BLOCK_LEN);
  uint32_t *ht = (uint32_t *)malloc(HT_SIZE * sizeof(uint32_t));

  uint64_t t0 = clock_ns();
  uint64_t acc = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    fill_payload(src, 0x40405060708090a0ULL + (uint64_t)r * 0x9e3779b97f4a7c15ULL);
    size_t clen = snappy_compress(src, comp, BLOCK_LEN + 8192, ht);
    size_t dlen = snappy_decompress(comp, clen, dst);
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

  printf("RESULT b0055_snappy_tag_codec checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(src);
  free(comp);
  free(dst);
  free(ht);
  return 0;
}
