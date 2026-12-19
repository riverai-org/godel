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

static inline int32_t hex_val(uint8_t c) {
  if (c >= '0' && c <= '9') return (int32_t)(c - '0');
  if (c >= 'A' && c <= 'F') return (int32_t)(c - 'A' + 10);
  if (c >= 'a' && c <= 'f') return (int32_t)(c - 'a' + 10);
  return -1;
}

static size_t qp_encode(const uint8_t *restrict src, size_t slen, uint8_t *restrict out) {
  static const char hex[16] = "0123456789ABCDEF";
  size_t w = 0, col = 0;
  for (size_t i = 0; i < slen; i++) {
    uint8_t c = src[i];
    if (c == '\r' && i + 1 < slen && src[i + 1] == '\n') { out[w++] = '\r'; col = 0; continue; }
    if (c == '\n') { out[w++] = '\n'; col = 0; continue; }
    bool at_eol = (i + 1 == slen) || src[i + 1] == '\n' || src[i + 1] == '\r';
    bool literal_ok = (c >= 33 && c <= 60) || (c >= 62 && c <= 126) || ((c == ' ' || c == '\t') && !at_eol);
    size_t need = literal_ok ? 1 : 3;
    if (col + need > 75) { out[w++] = '='; out[w++] = '\r'; out[w++] = '\n'; col = 0; }
    if (literal_ok) { out[w++] = c; col++; }
    else {
      out[w++] = '=';
      out[w++] = (uint8_t)hex[c >> 4];
      out[w++] = (uint8_t)hex[c & 15U];
      col += 3;
    }
  }
  return w;
}

static size_t qp_decode(const uint8_t *restrict src, size_t slen, uint8_t *restrict out) {
  size_t i = 0, w = 0;
  while (i < slen) {
    if (src[i] == '=') {
      if (i + 2 < slen && src[i + 1] == '\r' && src[i + 2] == '\n') { i += 3; continue; }
      if (i + 1 < slen && src[i + 1] == '\n') { i += 2; continue; }
      if (i + 2 < slen) {
        int32_t hi = hex_val(src[i + 1]), lo = hex_val(src[i + 2]);
        if (hi >= 0 && lo >= 0) { out[w++] = (uint8_t)((hi << 4) | lo); i += 3; continue; }
      }
    }
    out[w++] = src[i++];
  }
  return w;
}

int main(void) {
  const size_t raw_len = 262144;
  uint8_t *raw = (uint8_t *)malloc(raw_len);
  uint8_t *enc = (uint8_t *)malloc(raw_len * 3 + 1024);
  uint8_t *dec = (uint8_t *)malloc(raw_len + 64);
  uint64_t rng = 0x2280907ed0000001ULL;
  for (size_t i = 0; i < raw_len; i++) {
    rng = splitmix64(rng);
    uint64_t m = rng % 16ULL;
    if (m < 10) raw[i] = (uint8_t)('a' + ((rng >> 8) % 26ULL));
    else if (m == 10) raw[i] = ' ';
    else if (m == 11) raw[i] = '=';
    else if (m == 12) raw[i] = '\n';
    else raw[i] = (uint8_t)(0x80ULL | ((rng >> 16) & 0x7fULL));
  }
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 10; r++) {
    size_t elen = qp_encode(raw, raw_len, enc);
    size_t dlen = qp_decode(enc, elen, dec);
    uint64_t mism = 0, h = fnv_mix(elen, dlen);
    for (size_t j = 0; j < dlen; j += 32) {
      if (dec[j] != raw[j]) mism++;
      h = fnv_mix(h, enc[j]);
    }
    checksum = fnv_mix(checksum, h ^ (mism << 32) ^ (uint64_t)r);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0113_quoted_printable_codec checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(raw); free(enc); free(dec);
  return 0;
}
