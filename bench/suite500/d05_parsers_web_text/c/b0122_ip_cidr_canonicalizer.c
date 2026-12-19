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

static inline int32_t hex_dig(uint8_t c) {
  if (c >= '0' && c <= '9') return (int32_t)(c - '0');
  if (c >= 'a' && c <= 'f') return (int32_t)(c - 'a' + 10);
  if (c >= 'A' && c <= 'F') return (int32_t)(c - 'A' + 10);
  return -1;
}

typedef struct { uint64_t hi, lo; uint8_t prefix; } Ip6Cidr;

static Ip6Cidr ip6_parse(const uint8_t *restrict s, size_t n) {
  size_t slash = n;
  for (size_t i = 0; i < n; i++) { if (s[i] == '/') { slash = i; break; } }
  uint8_t pref = 128;
  if (slash + 1 < n) {
    uint32_t pv = 0;
    for (size_t i = slash + 1; i < n; i++) {
      if (s[i] >= '0' && s[i] <= '9') pv = pv * 10U + (uint32_t)(s[i] - '0');
    }
    pref = (pv > 128) ? 128 : (uint8_t)pv;
  }
  uint16_t left[8] = {0}, right[8] = {0};
  size_t lc = 0, rc = 0, p = 0;
  bool seen_dc = false;
  while (p < slash) {
    if (p + 1 < slash && s[p] == ':' && s[p + 1] == ':') { seen_dc = true; p += 2; continue; }
    if (s[p] == ':') { p++; continue; }
    uint32_t v = 0;
    while (p < slash && s[p] != ':') {
      int32_t d = hex_dig(s[p++]);
      if (d >= 0) v = (v << 4) | (uint32_t)d;
    }
    if (!seen_dc && lc < 8) left[lc++] = (uint16_t)(v & 0xffffU);
    else if (seen_dc && rc < 8) right[rc++] = (uint16_t)(v & 0xffffU);
  }
  uint16_t segs[8] = {0};
  for (size_t i = 0; i < lc; i++) segs[i] = left[i];
  size_t rbase = (rc <= 8) ? 8 - rc : 0;
  for (size_t i = 0; i < rc; i++) segs[rbase + i] = right[i];
  uint64_t hi = ((uint64_t)segs[0] << 48) | ((uint64_t)segs[1] << 32) | ((uint64_t)segs[2] << 16) | segs[3];
  uint64_t lo = ((uint64_t)segs[4] << 48) | ((uint64_t)segs[5] << 32) | ((uint64_t)segs[6] << 16) | segs[7];
  return (Ip6Cidr){ hi, lo, pref };
}

static size_t ip6_format_canonical(Ip6Cidr c, uint8_t *restrict out) {
  static const char hex[16] = "0123456789abcdef";
  uint16_t segs[8] = {
    (uint16_t)(c.hi >> 48), (uint16_t)(c.hi >> 32), (uint16_t)(c.hi >> 16), (uint16_t)c.hi,
    (uint16_t)(c.lo >> 48), (uint16_t)(c.lo >> 32), (uint16_t)(c.lo >> 16), (uint16_t)c.lo
  };
  size_t best_start = 8, best_len = 1, i = 0;
  while (i < 8) {
    if (segs[i] == 0) {
      size_t s0 = i;
      while (i < 8 && segs[i] == 0) i++;
      if (i - s0 > best_len) { best_start = s0; best_len = i - s0; }
    } else i++;
  }
  size_t w = 0, k = 0;
  while (k < 8) {
    if (k == best_start) { out[w++] = ':'; out[w++] = ':'; k += best_len; continue; }
    if (k > 0 && k != best_start + best_len) out[w++] = ':';
    uint16_t v = segs[k++];
    bool started = false;
    for (int nib = 3; nib >= 0; nib--) {
      unsigned d = (v >> (nib * 4)) & 15U;
      if (d != 0 || started || nib == 0) { out[w++] = (uint8_t)hex[d]; started = true; }
    }
  }
  out[w++] = '/';
  w += (size_t)sprintf((char *)(out + w), "%u", (unsigned)c.prefix);
  return w;
}

static inline bool ip6_matches(Ip6Cidr c, Ip6Cidr net) {
  uint64_t p = net.prefix;
  if (p == 0) return true;
  if (p <= 64) { uint64_t m = ~0ULL << (64 - p); return (c.hi & m) == (net.hi & m); }
  uint64_t lm = ~0ULL << (128 - p);
  return c.hi == net.hi && (c.lo & lm) == (net.lo & lm);
}

int main(void) {
  const size_t n_addrs = 35000;
  uint8_t *pool = (uint8_t *)malloc(n_addrs * 48);
  size_t *starts = (size_t *)malloc(n_addrs * sizeof(size_t));
  size_t *ends = (size_t *)malloc(n_addrs * sizeof(size_t));
  size_t plen = 0;
  uint64_t rng = 0x24301960c1da0001ULL;
  for (size_t i = 0; i < n_addrs; i++) {
    rng = splitmix64(rng);
    starts[i] = plen;
    unsigned a = (unsigned)(rng & 0xffffULL), b = (unsigned)((rng >> 16) & 0xffffULL);
    unsigned pref = (unsigned)(32 + ((rng >> 32) % 97ULL));
    if ((i & 1) == 0) plen += (size_t)sprintf((char *)(pool + plen), "2001:0db8:0000:0000:%x:0000:0000:%x/%u", a, b, pref);
    else plen += (size_t)sprintf((char *)(pool + plen), "fe80::%x:%x/%u", a, b, pref);
    ends[i] = plen;
  }
  Ip6Cidr net_doc = ip6_parse((const uint8_t *)"2001:db8::/32", 13);
  Ip6Cidr net_ll = ip6_parse((const uint8_t *)"fe80::/10", 9);
  uint8_t canon[64];
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 3; r++) {
    for (size_t i = 0; i < n_addrs; i++) {
      Ip6Cidr c1 = ip6_parse(pool + starts[i], ends[i] - starts[i]);
      size_t clen = ip6_format_canonical(c1, canon);
      Ip6Cidr c2 = ip6_parse(canon, clen);
      uint64_t m = (ip6_matches(c1, net_doc) ? 1ULL : 0ULL) | (ip6_matches(c1, net_ll) ? 2ULL : 0ULL);
      uint64_t eq = (c1.hi == c2.hi && c1.lo == c2.lo && c1.prefix == c2.prefix) ? 4ULL : 0ULL;
      uint64_t ch = m | eq;
      for (size_t k = 0; k < clen; k++) ch = fnv_mix(ch, canon[k]);
      checksum = fnv_mix(checksum, ch ^ (uint64_t)r);
    }
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0122_ip_cidr_canonicalizer checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(pool); free(starts); free(ends);
  return 0;
}
