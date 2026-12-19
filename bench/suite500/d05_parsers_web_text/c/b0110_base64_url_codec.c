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
  uint8_t std_enc[64];
  uint8_t url_enc[64];
  uint8_t dec[256];
} B64Tables;

static void b64_build(B64Tables *restrict t) {
  const char *std_s = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  const char *url_s = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
  memset(t->dec, 255, 256);
  for (size_t i = 0; i < 64; i++) {
    t->std_enc[i] = (uint8_t)std_s[i];
    t->url_enc[i] = (uint8_t)url_s[i];
    t->dec[(uint8_t)std_s[i]] = (uint8_t)i;
    t->dec[(uint8_t)url_s[i]] = (uint8_t)i;
  }
}

static size_t b64_encode(const B64Tables *restrict t, const uint8_t *restrict src,
                         size_t slen, bool url_safe, uint8_t *restrict out) {
  const uint8_t *restrict tab = url_safe ? t->url_enc : t->std_enc;
  size_t i = 0, w = 0;
  while (i + 3 <= slen) {
    uint32_t v = ((uint32_t)src[i] << 16) | ((uint32_t)src[i + 1] << 8) | (uint32_t)src[i + 2];
    out[w] = tab[(v >> 18) & 63U];
    out[w + 1] = tab[(v >> 12) & 63U];
    out[w + 2] = tab[(v >> 6) & 63U];
    out[w + 3] = tab[v & 63U];
    i += 3; w += 4;
  }
  size_t rem = slen - i;
  if (rem == 1) {
    uint32_t v = (uint32_t)src[i] << 16;
    out[w++] = tab[(v >> 18) & 63U];
    out[w++] = tab[(v >> 12) & 63U];
    if (!url_safe) { out[w++] = '='; out[w++] = '='; }
  } else if (rem == 2) {
    uint32_t v = ((uint32_t)src[i] << 16) | ((uint32_t)src[i + 1] << 8);
    out[w++] = tab[(v >> 18) & 63U];
    out[w++] = tab[(v >> 12) & 63U];
    out[w++] = tab[(v >> 6) & 63U];
    if (!url_safe) out[w++] = '=';
  }
  return w;
}

static size_t b64_decode(const B64Tables *restrict t, const uint8_t *restrict src,
                         size_t slen, uint8_t *restrict out) {
  while (slen > 0 && src[slen - 1] == '=') slen--;
  size_t i = 0, w = 0;
  while (i + 4 <= slen) {
    uint32_t v = ((uint32_t)t->dec[src[i]] << 18) | ((uint32_t)t->dec[src[i + 1]] << 12)
               | ((uint32_t)t->dec[src[i + 2]] << 6) | (uint32_t)t->dec[src[i + 3]];
    out[w] = (uint8_t)((v >> 16) & 0xffU);
    out[w + 1] = (uint8_t)((v >> 8) & 0xffU);
    out[w + 2] = (uint8_t)(v & 0xffU);
    i += 4; w += 3;
  }
  size_t rem = slen - i;
  if (rem == 2) {
    uint32_t a = t->dec[src[i]], b = t->dec[src[i + 1]];
    out[w++] = (uint8_t)(((a << 2) | (b >> 4)) & 0xffU);
  } else if (rem == 3) {
    uint32_t a = t->dec[src[i]], b = t->dec[src[i + 1]], c = t->dec[src[i + 2]];
    out[w++] = (uint8_t)(((a << 2) | (b >> 4)) & 0xffU);
    out[w++] = (uint8_t)(((b << 4) | (c >> 2)) & 0xffU);
  }
  return w;
}

int main(void) {
  B64Tables tabs;
  b64_build(&tabs);
  const size_t buf_len = 524288;
  uint8_t *raw = (uint8_t *)malloc(buf_len);
  uint8_t *enc = (uint8_t *)malloc((buf_len * 4) / 3 + 16);
  uint8_t *dec = (uint8_t *)malloc(buf_len + 16);
  uint64_t rng = 0x2240ba5e64000001ULL;
  for (size_t i = 0; i < buf_len; i++) { rng = splitmix64(rng); raw[i] = (uint8_t)rng; }
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 16; r++) {
    bool url_safe = (r & 1) == 1;
    size_t slen = buf_len - (r % 3);
    size_t elen = b64_encode(&tabs, raw, slen, url_safe, enc);
    size_t dlen = b64_decode(&tabs, enc, elen, dec);
    uint64_t mism = 0, h = fnv_mix(elen, dlen);
    for (size_t j = 0; j < dlen; j += 64) {
      if (dec[j] != raw[j]) mism++;
      h = fnv_mix(h, enc[j]);
    }
    checksum = fnv_mix(checksum, h ^ (mism << 32));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0110_base64_url_codec checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(raw); free(enc); free(dec);
  return 0;
}
