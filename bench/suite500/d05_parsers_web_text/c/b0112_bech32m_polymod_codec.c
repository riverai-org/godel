#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { BECH32_CONST = 1U, BECH32M_CONST = 0x2bc830a3U };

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

static inline uint32_t polymod_step(uint32_t chk0, uint8_t v) {
  uint32_t b = chk0 >> 25;
  uint32_t chk = ((chk0 & 0x1ffffffU) << 5) ^ (uint32_t)v;
  if (b & 1U) chk ^= 0x3b6a57b2U;
  if (b & 2U) chk ^= 0x26508e6dU;
  if (b & 4U) chk ^= 0x1ea119faU;
  if (b & 8U) chk ^= 0x3d4233ddU;
  if (b & 16U) chk ^= 0x2a1462b3U;
  return chk;
}

static inline uint32_t hrp_polymod(const uint8_t *restrict hrp, size_t hlen) {
  uint32_t chk = 1;
  for (size_t i = 0; i < hlen; i++) chk = polymod_step(chk, hrp[i] >> 5);
  chk = polymod_step(chk, 0);
  for (size_t i = 0; i < hlen; i++) chk = polymod_step(chk, hrp[i] & 31U);
  return chk;
}

static inline size_t convert_8_to_5(const uint8_t *restrict src, size_t slen, uint8_t *restrict out) {
  uint32_t acc = 0, bits = 0;
  size_t w = 0;
  for (size_t i = 0; i < slen; i++) {
    acc = (acc << 8) | src[i];
    bits += 8;
    while (bits >= 5) { bits -= 5; out[w++] = (uint8_t)((acc >> bits) & 31U); }
  }
  if (bits > 0) out[w++] = (uint8_t)((acc << (5 - bits)) & 31U);
  return w;
}

static inline size_t convert_5_to_8(const uint8_t *restrict src, size_t slen, uint8_t *restrict out) {
  uint32_t acc = 0, bits = 0;
  size_t w = 0;
  for (size_t i = 0; i < slen; i++) {
    acc = (acc << 5) | src[i];
    bits += 5;
    if (bits >= 8) { bits -= 8; out[w++] = (uint8_t)((acc >> bits) & 0xffU); }
  }
  return w;
}

typedef struct {
  uint8_t charset[32];
  uint8_t rev[128];
} Bech32Codec;

static void b32m_build(Bech32Codec *restrict c) {
  const char *s = "qpzry9x8gf2tvdw0s3jn54khce6mua7l";
  memset(c->rev, 255, 128);
  for (size_t i = 0; i < 32; i++) {
    c->charset[i] = (uint8_t)s[i];
    c->rev[(uint8_t)s[i]] = (uint8_t)i;
  }
}

static size_t b32m_encode(const Bech32Codec *restrict c, const uint8_t *restrict hrp, size_t hlen,
                          uint8_t ver, const uint8_t *restrict prog, size_t plen, uint8_t *restrict out) {
  uint8_t data5[64];
  data5[0] = ver;
  size_t dlen = 1 + convert_8_to_5(prog, plen, data5 + 1);
  uint32_t chk = hrp_polymod(hrp, hlen);
  for (size_t i = 0; i < dlen; i++) chk = polymod_step(chk, data5[i]);
  for (size_t i = 0; i < 6; i++) chk = polymod_step(chk, 0);
  chk ^= (ver == 0) ? BECH32_CONST : BECH32M_CONST;
  size_t w = 0;
  for (size_t i = 0; i < hlen; i++) out[w++] = hrp[i];
  out[w++] = '1';
  for (size_t i = 0; i < dlen; i++) out[w++] = c->charset[data5[i]];
  for (size_t i = 0; i < 6; i++) out[w++] = c->charset[(chk >> ((5 - i) * 5)) & 31U];
  return w;
}

static bool b32m_decode(const Bech32Codec *restrict c, const uint8_t *restrict src, size_t slen,
                        uint8_t *restrict out, uint8_t *restrict out_ver, size_t *restrict out_len) {
  size_t sep = slen;
  for (size_t i = slen; i > 0; i--) { if (src[i - 1] == '1') { sep = i - 1; break; } }
  if (sep == slen || sep + 7 > slen) { *out_ver = 0; *out_len = 0; return false; }
  uint32_t chk = hrp_polymod(src, sep);
  uint8_t data5[72];
  size_t dcount = slen - sep - 1;
  for (size_t k = 0; k < dcount; k++) {
    uint8_t ch = src[sep + 1 + k];
    if (ch >= 128) { *out_ver = 0; *out_len = 0; return false; }
    uint8_t v = c->rev[ch];
    if (v == 255) { *out_ver = 0; *out_len = 0; return false; }
    data5[k] = v;
    chk = polymod_step(chk, v);
  }
  uint8_t ver = data5[0];
  uint32_t expected = (ver == 0) ? BECH32_CONST : BECH32M_CONST;
  *out_ver = ver;
  if (chk != expected) { *out_len = 0; return false; }
  *out_len = convert_5_to_8(data5 + 1, dcount - 7, out);
  return true;
}

int main(void) {
  Bech32Codec codec;
  b32m_build(&codec);
  const uint8_t hrp0[2] = {'b', 'c'}, hrp1[2] = {'t', 'b'};
  uint8_t prog[32], enc[96], dec[40];
  uint64_t rng = 0x2270bec432000001ULL;
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < 70000; i++) {
    rng = splitmix64(rng);
    uint8_t ver = (uint8_t)(i & 1U);
    size_t plen = (ver == 0) ? 20 : 32;
    for (size_t k = 0; k < plen; k++) {
      prog[k] = (uint8_t)((rng >> ((k & 7U) * 8U)) + i + k);
    }
    const uint8_t *hrp = ((i & 2) == 0) ? hrp0 : hrp1;
    size_t elen = b32m_encode(&codec, hrp, 2, ver, prog, plen, enc);
    uint8_t dver = 0; size_t dlen = 0;
    bool ok = b32m_decode(&codec, enc, elen, dec, &dver, &dlen);
    uint64_t h = fnv_mix(ok ? 1ULL : 0ULL, ((uint64_t)dver << 16) | ((uint64_t)dlen << 8) | (uint64_t)elen);
    for (size_t k = 0; k < elen; k++) h = fnv_mix(h, enc[k]);
    checksum = fnv_mix(checksum, h);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0112_bech32m_polymod_codec checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
