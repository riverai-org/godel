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
  HT_MASK = 4095,
  MIN_MATCH = 4,
  MFLIMIT = 12,
  LAST_LITS = 5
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

static inline uint32_t read_u32_le(const uint8_t *restrict buf, size_t p) {
  uint32_t v;
  memcpy(&v, buf + p, 4);
  return v;
}

static inline size_t lz4_hash(uint32_t v) {
  return (size_t)((v * 2654435761U) >> 20) & HT_MASK;
}

static void fill_structured_log(uint8_t *restrict dst, uint64_t seed0) {
  uint64_t rng = seed0;
  uint8_t dict[256];
  for (size_t i = 0; i < 256; i++) {
    rng = splitmix64(rng);
    dict[i] = (uint8_t)((rng & 63ULL) + 32ULL);
  }
  size_t p = 0;
  while (p < BLOCK_LEN) {
    rng = splitmix64(rng);
    uint64_t m = rng & 7ULL;
    if (m < 4 && p + 24 <= BLOCK_LEN) {
      size_t off = (size_t)((rng >> 4) & 223ULL);
      size_t ln = (size_t)((rng >> 12) & 15ULL) + 6;
      for (size_t k = 0; k < ln; k++) {
        if (p + k < BLOCK_LEN) dst[p + k] = dict[(off + k) & 255];
      }
      p += ln;
    } else if (m == 4 && p + 20 <= BLOCK_LEN) {
      uint8_t fill_b = (uint8_t)((rng >> 8) & 15ULL);
      size_t ln = (size_t)((rng >> 16) & 15ULL) + 5;
      for (size_t k = 0; k < ln; k++) {
        if (p + k < BLOCK_LEN) dst[p + k] = fill_b;
      }
      p += ln;
    } else {
      dst[p++] = (uint8_t)((rng >> 8) & 255ULL);
    }
  }
}

static size_t lz4_compress_block(const uint8_t *restrict src, uint8_t *restrict out,
                                 size_t out_cap, uint32_t *restrict ht) {
  memset(ht, 0, HT_SIZE * sizeof(uint32_t));
  const size_t mflimit = BLOCK_LEN - MFLIMIT;
  const size_t matchlimit = BLOCK_LEN - LAST_LITS;
  size_t anchor = 0, ip = 1, op = 0;
  ht[lz4_hash(read_u32_le(src, 0))] = 0;

  while (ip < mflimit) {
    size_t search_miss = 64;
    size_t ref_p = 0;
    int found = 0;
    while (ip < mflimit) {
      uint32_t v = read_u32_le(src, ip);
      size_t h = lz4_hash(v);
      ref_p = (size_t)ht[h];
      ht[h] = (uint32_t)ip;
      if (ref_p < ip && ip - ref_p <= 65535 && read_u32_le(src, ref_p) == v) {
        found = 1;
        break;
      }
      search_miss++;
      size_t step = search_miss >> 6;
      ip = (ip + step < mflimit) ? (ip + step) : mflimit;
    }
    if (!found) break;

    size_t lit_len = ip - anchor;
    size_t match_len = MIN_MATCH;
    while (ip + match_len < matchlimit && src[ref_p + match_len] == src[ip + match_len]) {
      match_len++;
    }
    if (op + lit_len + 16 > out_cap) return op;

    size_t ml_code = match_len - MIN_MATCH;
    size_t l_nib = (lit_len >= 15) ? 15 : lit_len;
    size_t m_nib = (ml_code >= 15) ? 15 : ml_code;
    out[op++] = (uint8_t)((l_nib << 4) | m_nib);
    if (lit_len >= 15) {
      size_t rem = lit_len - 15;
      while (rem >= 255) {
        out[op++] = 255;
        rem -= 255;
      }
      out[op++] = (uint8_t)rem;
    }
    memcpy(out + op, src + anchor, lit_len);
    op += lit_len;
    size_t dist = ip - ref_p;
    out[op++] = (uint8_t)(dist & 255U);
    out[op++] = (uint8_t)((dist >> 8) & 255U);
    if (ml_code >= 15) {
      size_t rem = ml_code - 15;
      while (rem >= 255) {
        out[op++] = 255;
        rem -= 255;
      }
      out[op++] = (uint8_t)rem;
    }

    ip += match_len;
    anchor = ip;
    if (ip >= mflimit) break;
    if (ip >= 2) ht[lz4_hash(read_u32_le(src, ip - 2))] = (uint32_t)(ip - 2);
  }

  size_t last_lit = BLOCK_LEN - anchor;
  if (op + last_lit + 16 <= out_cap) {
    if (last_lit >= 15) {
      out[op++] = 0xf0;
      size_t rem = last_lit - 15;
      while (rem >= 255) {
        out[op++] = 255;
        rem -= 255;
      }
      out[op++] = (uint8_t)rem;
    } else {
      out[op++] = (uint8_t)(last_lit << 4);
    }
    memcpy(out + op, src + anchor, last_lit);
    op += last_lit;
  }
  return op;
}

static size_t lz4_decompress_block(const uint8_t *restrict comp, size_t comp_len,
                                   uint8_t *restrict dst) {
  size_t ip = 0, op = 0;
  while (ip < comp_len && op < BLOCK_LEN) {
    size_t token = (size_t)comp[ip++];
    size_t lit_len = token >> 4;
    if (lit_len == 15) {
      size_t s = 255;
      while (s == 255 && ip < comp_len) {
        s = (size_t)comp[ip++];
        lit_len += s;
      }
    }
    for (size_t k = 0; k < lit_len && ip < comp_len && op < BLOCK_LEN; k++) {
      dst[op++] = comp[ip++];
    }
    if (ip >= comp_len || op >= BLOCK_LEN || ip + 2 > comp_len) break;
    size_t dist = (size_t)comp[ip] | ((size_t)comp[ip + 1] << 8);
    ip += 2;
    size_t match_len = (token & 15U) + MIN_MATCH;
    if ((token & 15U) == 15) {
      size_t s = 255;
      while (s == 255 && ip < comp_len) {
        s = (size_t)comp[ip++];
        match_len += s;
      }
    }
    if (dist > 0 && dist <= op) {
      for (size_t k = 0; k < match_len && op < BLOCK_LEN; k++) {
        dst[op] = dst[op - dist];
        op++;
      }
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
    fill_structured_log(src, 0x3030405060708090ULL + (uint64_t)r * 0x9e3779b97f4a7c15ULL);
    size_t clen = lz4_compress_block(src, comp, BLOCK_LEN + 8192, ht);
    size_t dlen = lz4_decompress_block(comp, clen, dst);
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

  printf("RESULT b0054_lz4_block_codec checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(src);
  free(comp);
  free(dst);
  free(ht);
  return 0;
}
