#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum {
  N_LABELS = 32768,
  MAX_CP = 32,
  MAX_ENC = 128,
  BASE = 36,
  TMIN = 1,
  TMAX = 26,
  SKEW = 38,
  DAMP = 700,
  INIT_BIAS = 72,
  INIT_N = 128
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

static inline uint8_t encode_digit(uint32_t d) {
  return (uint8_t)((d < 26) ? (d + 97U) : (d - 26U + 48U));
}

static inline uint32_t decode_digit(uint8_t ch) {
  if (ch >= '0' && ch <= '9') return (uint32_t)(ch - '0' + 26);
  if (ch >= 'a' && ch <= 'z') return (uint32_t)(ch - 'a');
  if (ch >= 'A' && ch <= 'Z') return (uint32_t)(ch - 'A');
  return BASE;
}

static uint32_t adapt_bias(uint32_t delta, uint32_t numpoints, int first) {
  delta = first ? (delta / DAMP) : (delta >> 1);
  delta += delta / numpoints;
  uint32_t k = 0;
  const uint32_t thresh = ((BASE - TMIN) * TMAX) / 2;
  while (delta > thresh) {
    delta /= (BASE - TMIN);
    k += BASE;
  }
  return k + (((BASE - TMIN + 1) * delta) / (delta + SKEW));
}

static size_t punycode_encode(const uint32_t *restrict src, size_t slen, uint8_t *restrict out) {
  size_t op = 0;
  for (size_t i = 0; i < slen; i++) {
    if (src[i] < 128U) out[op++] = (uint8_t)src[i];
  }
  size_t b = op, h = b;
  if (b > 0) out[op++] = '-';
  uint32_t n = INIT_N, delta = 0, bias = INIT_BIAS;

  while (h < slen) {
    uint32_t m = 0x7fffffffU;
    for (size_t i = 0; i < slen; i++) {
      if (src[i] >= n && src[i] < m) m = src[i];
    }
    delta += (m - n) * (uint32_t)(h + 1);
    n = m;
    for (size_t i = 0; i < slen; i++) {
      if (src[i] < n) {
        delta++;
      } else if (src[i] == n) {
        uint32_t q = delta;
        for (uint32_t k = BASE;; k += BASE) {
          uint32_t t = (k <= bias) ? TMIN : ((k >= bias + TMAX) ? TMAX : (k - bias));
          if (q < t) break;
          uint32_t denom = BASE - t;
          out[op++] = encode_digit(t + ((q - t) % denom));
          q = (q - t) / denom;
        }
        out[op++] = encode_digit(q);
        bias = adapt_bias(delta, (uint32_t)(h + 1), h == b);
        delta = 0;
        h++;
      }
    }
    delta++;
    n++;
  }
  return op;
}

static size_t punycode_decode(const uint8_t *restrict enc, size_t elen, uint32_t *restrict dst) {
  size_t delim = 0;
  int has_delim = 0;
  for (size_t i = 0; i < elen; i++) {
    if (enc[i] == '-') { delim = i; has_delim = 1; }
  }
  size_t out_len = 0;
  if (has_delim) {
    for (size_t i = 0; i < delim && out_len < MAX_CP; i++) dst[out_len++] = enc[i];
  }
  size_t ip = has_delim ? (delim + 1) : 0;
  uint32_t n = INIT_N, idx = 0, bias = INIT_BIAS;

  while (ip < elen && out_len < MAX_CP) {
    uint32_t oldi = idx, w = 1;
    for (uint32_t k = BASE; ip < elen; k += BASE) {
      uint32_t digit = decode_digit(enc[ip++]);
      idx += digit * w;
      uint32_t t = (k <= bias) ? TMIN : ((k >= bias + TMAX) ? TMAX : (k - bias));
      if (digit < t) break;
      w *= (BASE - t);
    }
    uint32_t next_len = (uint32_t)(out_len + 1);
    bias = adapt_bias(idx - oldi, next_len, oldi == 0);
    n += idx / next_len;
    idx %= next_len;
    for (size_t j = out_len; j > idx; j--) dst[j] = dst[j - 1];
    dst[idx] = n;
    out_len++;
    idx++;
  }
  return out_len;
}

int main(void) {
  uint32_t src[MAX_CP], dst[MAX_CP];
  uint8_t enc[MAX_ENC];

  uint64_t t0 = clock_ns();
  uint64_t acc = 0xcbf29ce484222325ULL, rng = 0x4343545465657676ULL, mis = 0;
  for (size_t l = 0; l < N_LABELS; l++) {
    rng = splitmix64(rng);
    size_t slen = (size_t)(rng & 15ULL) + 8;
    for (size_t i = 0; i < slen; i++) {
      rng = splitmix64(rng);
      uint64_t m = rng & 3ULL;
      if (m < 2) src[i] = 97U + (uint32_t)((rng >> 4) % 26ULL);
      else if (m == 2) src[i] = 0x00e0U + (uint32_t)((rng >> 4) & 63ULL);
      else src[i] = 0x4e00U + (uint32_t)((rng >> 4) & 4095ULL);
    }
    size_t elen = punycode_encode(src, slen, enc);
    size_t dlen = punycode_decode(enc, elen, dst);
    if (dlen != slen) mis++;
    for (size_t i = 0; i < slen; i++) if (dst[i] != src[i]) mis++;
    uint64_t eh = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < elen; i++) eh = (eh ^ (uint64_t)enc[i]) * 0x100000001b3ULL;
    acc = (acc ^ (uint64_t)elen ^ eh) * 0x100000001b3ULL;
  }
  acc ^= (mis << 40);
  uint64_t t1 = clock_ns();

  printf("RESULT b0074_punycode_bootstring checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  return 0;
}
