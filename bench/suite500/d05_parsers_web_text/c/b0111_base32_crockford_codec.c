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
  uint8_t rfc_enc[32];
  uint8_t crk_enc[32];
  uint8_t rfc_dec[256];
  uint8_t crk_dec[256];
} B32Tables;

static void b32_build(B32Tables *restrict t) {
  const char *rfc = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";
  const char *crk = "0123456789ABCDEFGHJKMNPQRSTVWXYZ";
  memset(t->rfc_dec, 255, 256);
  memset(t->crk_dec, 255, 256);
  for (size_t i = 0; i < 32; i++) {
    uint8_t rc = (uint8_t)rfc[i], cc = (uint8_t)crk[i];
    t->rfc_enc[i] = rc;
    t->crk_enc[i] = cc;
    t->rfc_dec[rc] = (uint8_t)i;
    if (rc >= 'A' && rc <= 'Z') t->rfc_dec[rc + 32] = (uint8_t)i;
    t->crk_dec[cc] = (uint8_t)i;
    if (cc >= 'A' && cc <= 'Z') t->crk_dec[cc + 32] = (uint8_t)i;
  }
  t->crk_dec['O'] = 0; t->crk_dec['o'] = 0;
  t->crk_dec['I'] = 1; t->crk_dec['i'] = 1;
  t->crk_dec['L'] = 1; t->crk_dec['l'] = 1;
}

static size_t b32_encode(const B32Tables *restrict t, const uint8_t *restrict src,
                         size_t slen, bool crockford, uint8_t *restrict out) {
  const uint8_t *restrict tab = crockford ? t->crk_enc : t->rfc_enc;
  uint64_t bitbuf = 0;
  uint32_t nbits = 0;
  size_t w = 0;
  for (size_t i = 0; i < slen; i++) {
    bitbuf = (bitbuf << 8) | src[i];
    nbits += 8;
    while (nbits >= 5) {
      nbits -= 5;
      out[w++] = tab[(bitbuf >> nbits) & 31ULL];
    }
  }
  if (nbits > 0) out[w++] = tab[(bitbuf << (5 - nbits)) & 31ULL];
  if (!crockford) {
    while ((w & 7U) != 0) out[w++] = '=';
  }
  return w;
}

static size_t b32_decode(const B32Tables *restrict t, const uint8_t *restrict src,
                         size_t slen, bool crockford, uint8_t *restrict out) {
  const uint8_t *restrict tab = crockford ? t->crk_dec : t->rfc_dec;
  uint64_t bitbuf = 0;
  uint32_t nbits = 0;
  size_t w = 0;
  for (size_t i = 0; i < slen; i++) {
    uint8_t c = src[i];
    if (c == '=' || c == '-') continue;
    uint8_t v = tab[c];
    if (v == 255) continue;
    bitbuf = (bitbuf << 5) | v;
    nbits += 5;
    if (nbits >= 8) {
      nbits -= 8;
      out[w++] = (uint8_t)((bitbuf >> nbits) & 0xffULL);
    }
  }
  return w;
}

int main(void) {
  B32Tables tabs;
  b32_build(&tabs);
  const size_t buf_len = 327680;
  uint8_t *raw = (uint8_t *)malloc(buf_len);
  uint8_t *enc = (uint8_t *)malloc((buf_len * 8) / 5 + 16);
  uint8_t *dec = (uint8_t *)malloc(buf_len + 16);
  uint64_t rng = 0x2250ba5e32000001ULL;
  for (size_t i = 0; i < buf_len; i++) { rng = splitmix64(rng); raw[i] = (uint8_t)rng; }
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 10; r++) {
    bool crock = (r & 1) == 1;
    size_t slen = buf_len - (r % 5);
    size_t elen = b32_encode(&tabs, raw, slen, crock, enc);
    size_t dlen = b32_decode(&tabs, enc, elen, crock, dec);
    uint64_t mism = 0, h = fnv_mix(elen, dlen);
    for (size_t j = 0; j < dlen; j += 64) {
      if (dec[j] != raw[j]) mism++;
      h = fnv_mix(h, enc[j]);
    }
    checksum = fnv_mix(checksum, h ^ (mism << 32));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0111_base32_crockford_codec checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(raw); free(enc); free(dec);
  return 0;
}
