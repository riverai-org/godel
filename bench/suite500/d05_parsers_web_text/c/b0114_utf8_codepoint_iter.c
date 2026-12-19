#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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
  uint8_t *data;
  size_t len;
  size_t cap;
} ByteBuf;

static inline void buf_reserve(ByteBuf *restrict b, size_t extra) {
  if (b->len + extra <= b->cap) return;
  size_t nc = b->cap ? b->cap * 2 : 1024;
  while (nc < b->len + extra) nc *= 2;
  b->data = (uint8_t *)realloc(b->data, nc);
  b->cap = nc;
}

static inline void buf_push(ByteBuf *restrict b, uint8_t c) {
  if (b->len == b->cap) buf_reserve(b, 1);
  b->data[b->len++] = c;
}

static inline void push_cp_utf8(ByteBuf *restrict out, uint32_t cp) {
  buf_reserve(out, 4);
  if (cp < 0x80) out->data[out->len++] = (uint8_t)cp;
  else if (cp < 0x800) {
    out->data[out->len++] = (uint8_t)(0xc0U | (cp >> 6));
    out->data[out->len++] = (uint8_t)(0x80U | (cp & 0x3fU));
  } else if (cp < 0x10000) {
    out->data[out->len++] = (uint8_t)(0xe0U | (cp >> 12));
    out->data[out->len++] = (uint8_t)(0x80U | ((cp >> 6) & 0x3fU));
    out->data[out->len++] = (uint8_t)(0x80U | (cp & 0x3fU));
  } else {
    out->data[out->len++] = (uint8_t)(0xf0U | (cp >> 18));
    out->data[out->len++] = (uint8_t)(0x80U | ((cp >> 12) & 0x3fU));
    out->data[out->len++] = (uint8_t)(0x80U | ((cp >> 6) & 0x3fU));
    out->data[out->len++] = (uint8_t)(0x80U | (cp & 0x3fU));
  }
}

static ByteBuf generate_utf8_corpus(size_t n_cps) {
  ByteBuf buf = { (uint8_t *)malloc(n_cps * 3 + 64), 0, n_cps * 3 + 64 };
  uint64_t rng = 0x229007f800000001ULL;
  for (size_t i = 0; i < n_cps; i++) {
    rng = splitmix64(rng);
    if ((i % 4096) == 4095) {
      buf_push(&buf, 0xc0); buf_push(&buf, 0xaf);
      buf_push(&buf, 0xed); buf_push(&buf, 0xa0); buf_push(&buf, 0x80);
      continue;
    }
    uint64_t bucket = rng & 7ULL;
    uint32_t cp = (bucket < 4) ? (32U + (uint32_t)((rng >> 8) % 95ULL))
                : (bucket == 4) ? (0x00c0U + (uint32_t)((rng >> 8) % 0x0400ULL))
                : (bucket == 5) ? (0x4e00U + (uint32_t)((rng >> 8) % 0x2000ULL))
                : (bucket == 6) ? (0x2000U + (uint32_t)((rng >> 8) % 0x0300ULL))
                : (0x1f300U + (uint32_t)((rng >> 8) % 0x0300ULL));
    push_cp_utf8(&buf, cp);
  }
  return buf;
}

static uint64_t validate_and_iterate_utf8(const uint8_t *restrict src, size_t n) {
  size_t pos = 0;
  uint64_t counts[5] = {0}, invalid = 0, cp_sum = 0;
  while (pos < n) {
    uint8_t b0 = src[pos];
    if (b0 < 0x80) {
      counts[0]++; cp_sum += b0; pos++;
    } else if (b0 >= 0xc2 && b0 <= 0xdf) {
      if (pos + 1 < n && (src[pos + 1] & 0xc0U) == 0x80U) {
        uint32_t cp = ((uint32_t)(b0 & 0x1fU) << 6) | (src[pos + 1] & 0x3fU);
        counts[1]++; cp_sum += cp; pos += 2;
      } else { invalid++; pos++; }
    } else if (b0 >= 0xe0 && b0 <= 0xef) {
      if (pos + 2 < n) {
        uint8_t b1 = src[pos + 1], b2 = src[pos + 2];
        bool b1_ok = (b0 == 0xe0) ? (b1 >= 0xa0 && b1 <= 0xbf)
                   : (b0 == 0xed) ? (b1 >= 0x80 && b1 <= 0x9f)
                   : ((b1 & 0xc0U) == 0x80U);
        if (b1_ok && (b2 & 0xc0U) == 0x80U) {
          uint32_t cp = ((uint32_t)(b0 & 0x0fU) << 12) | ((uint32_t)(b1 & 0x3fU) << 6) | (b2 & 0x3fU);
          counts[(cp >= 0x4e00 && cp <= 0x9fff) ? 3 : 2]++;
          cp_sum += cp; pos += 3; continue;
        }
      }
      invalid++; pos++;
    } else if (b0 >= 0xf0 && b0 <= 0xf4) {
      if (pos + 3 < n) {
        uint8_t b1 = src[pos + 1], b2 = src[pos + 2], b3 = src[pos + 3];
        bool b1_ok = (b0 == 0xf0) ? (b1 >= 0x90 && b1 <= 0xbf)
                   : (b0 == 0xf4) ? (b1 >= 0x80 && b1 <= 0x8f)
                   : ((b1 & 0xc0U) == 0x80U);
        if (b1_ok && (b2 & 0xc0U) == 0x80U && (b3 & 0xc0U) == 0x80U) {
          uint32_t cp = ((uint32_t)(b0 & 0x07U) << 18) | ((uint32_t)(b1 & 0x3fU) << 12)
                      | ((uint32_t)(b2 & 0x3fU) << 6) | (b3 & 0x3fU);
          counts[4]++; cp_sum += cp; pos += 4; continue;
        }
      }
      invalid++; pos++;
    } else { invalid++; pos++; }
  }
  uint64_t h = fnv_mix(cp_sum, invalid);
  for (size_t i = 0; i < 5; i++) h = fnv_mix(h, counts[i]);
  return h;
}

int main(void) {
  ByteBuf corpus = generate_utf8_corpus(600000);
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 8; r++) {
    checksum = fnv_mix(checksum, validate_and_iterate_utf8(corpus.data, corpus.len) ^ (uint64_t)r);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0114_utf8_codepoint_iter checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(corpus.data);
  return 0;
}
