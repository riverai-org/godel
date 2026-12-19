#define _POSIX_C_SOURCE 200809L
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

static ByteBuf generate_utf8(size_t n_cps) {
  ByteBuf buf = { (uint8_t *)malloc(n_cps * 3 + 64), 0, n_cps * 3 + 64 };
  uint64_t rng = 0x230007f160000001ULL;
  for (size_t i = 0; i < n_cps; i++) {
    rng = splitmix64(rng);
    uint64_t b = rng & 7ULL;
    uint32_t cp = (b < 3) ? (32U + (uint32_t)((rng >> 8) % 95ULL))
                : (b < 5) ? (0x00c0U + (uint32_t)((rng >> 8) % 0x0500ULL))
                : (b < 7) ? (0x3040U + (uint32_t)((rng >> 8) % 0x4000ULL))
                : (0x10000U + (uint32_t)((rng >> 8) % 0x10000ULL));
    push_cp_utf8(&buf, cp);
  }
  return buf;
}

static size_t utf8_to_utf16le(const uint8_t *restrict src, size_t slen, uint8_t *restrict out) {
  size_t i = 0, w = 0;
  while (i < slen) {
    uint8_t b0 = src[i];
    if (b0 < 0x80) {
      out[w++] = b0; out[w++] = 0; i++;
    } else if (b0 < 0xe0 && i + 1 < slen) {
      uint32_t cp = ((uint32_t)(b0 & 0x1fU) << 6) | (src[i + 1] & 0x3fU);
      out[w++] = (uint8_t)cp; out[w++] = (uint8_t)(cp >> 8); i += 2;
    } else if (b0 < 0xf0 && i + 2 < slen) {
      uint32_t cp = ((uint32_t)(b0 & 0x0fU) << 12) | ((uint32_t)(src[i + 1] & 0x3fU) << 6) | (src[i + 2] & 0x3fU);
      out[w++] = (uint8_t)cp; out[w++] = (uint8_t)(cp >> 8); i += 3;
    } else if (i + 3 < slen) {
      uint32_t cp = ((uint32_t)(b0 & 0x07U) << 18) | ((uint32_t)(src[i + 1] & 0x3fU) << 12)
                  | ((uint32_t)(src[i + 2] & 0x3fU) << 6) | (src[i + 3] & 0x3fU);
      uint32_t sub = cp - 0x10000U;
      uint32_t hi = 0xd800U | (sub >> 10);
      uint32_t lo = 0xdc00U | (sub & 0x3ffU);
      out[w++] = (uint8_t)hi; out[w++] = (uint8_t)(hi >> 8);
      out[w++] = (uint8_t)lo; out[w++] = (uint8_t)(lo >> 8);
      i += 4;
    } else i++;
  }
  return w;
}

static size_t utf16le_to_utf8(const uint8_t *restrict src, size_t slen, uint8_t *restrict out) {
  size_t i = 0, w = 0;
  while (i + 1 < slen) {
    uint32_t u0 = (uint32_t)src[i] | ((uint32_t)src[i + 1] << 8);
    i += 2;
    uint32_t cp = u0;
    if (u0 >= 0xd800 && u0 <= 0xdbff && i + 1 < slen) {
      uint32_t u1 = (uint32_t)src[i] | ((uint32_t)src[i + 1] << 8);
      if (u1 >= 0xdc00 && u1 <= 0xdfff) {
        cp = 0x10000U + (((u0 - 0xd800U) << 10) | (u1 - 0xdc00U));
        i += 2;
      }
    }
    if (cp < 0x80) out[w++] = (uint8_t)cp;
    else if (cp < 0x800) {
      out[w++] = (uint8_t)(0xc0U | (cp >> 6));
      out[w++] = (uint8_t)(0x80U | (cp & 0x3fU));
    } else if (cp < 0x10000) {
      out[w++] = (uint8_t)(0xe0U | (cp >> 12));
      out[w++] = (uint8_t)(0x80U | ((cp >> 6) & 0x3fU));
      out[w++] = (uint8_t)(0x80U | (cp & 0x3fU));
    } else {
      out[w++] = (uint8_t)(0xf0U | (cp >> 18));
      out[w++] = (uint8_t)(0x80U | ((cp >> 12) & 0x3fU));
      out[w++] = (uint8_t)(0x80U | ((cp >> 6) & 0x3fU));
      out[w++] = (uint8_t)(0x80U | (cp & 0x3fU));
    }
  }
  return w;
}

int main(void) {
  ByteBuf u8src = generate_utf8(300000);
  uint8_t *u16buf = (uint8_t *)malloc(u8src.len * 2 + 16);
  uint8_t *u8back = (uint8_t *)malloc(u8src.len + 16);
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 8; r++) {
    size_t n16 = utf8_to_utf16le(u8src.data, u8src.len, u16buf);
    size_t n8 = utf16le_to_utf8(u16buf, n16, u8back);
    uint64_t mism = 0, h = fnv_mix(n16, n8);
    for (size_t j = 0; j < n8; j += 32) {
      if (u8back[j] != u8src.data[j]) mism++;
      h = fnv_mix(h, u16buf[j]);
    }
    checksum = fnv_mix(checksum, h ^ (mism << 32) ^ (uint64_t)r);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0115_utf8_utf16le_transcoder checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(u8src.data); free(u16buf); free(u8back);
  return 0;
}
