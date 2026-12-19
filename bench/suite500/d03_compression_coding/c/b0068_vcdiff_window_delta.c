#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { WIN_LEN = 65536, ROUNDS = 16, HT_SIZE = 8192, HT_MASK = 8191, S_NEAR = 4 };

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

static inline size_t h4(uint8_t a, uint8_t b, uint8_t c, uint8_t d) {
  uint32_t v = (uint32_t)a | ((uint32_t)b << 8) | ((uint32_t)c << 16) | ((uint32_t)d << 24);
  return (size_t)((v * 2654435761U) >> 19) & HT_MASK;
}

typedef struct {
  size_t near[4];
  size_t next_slot;
  size_t same[768];
} AddrCache;

static inline void ac_update(AddrCache *restrict ac, size_t addr) {
  ac->near[ac->next_slot & 3] = addr;
  ac->next_slot = (ac->next_slot + 1) & 3;
  ac->same[addr % 768] = addr;
}

static inline uint8_t ac_encode(AddrCache *restrict ac, size_t addr, size_t here,
                                size_t *out_val) {
  size_t best_d = addr;
  uint8_t best_m = 0;
  if (here >= addr && here - addr < best_d) {
    best_d = here - addr;
    best_m = 1;
  }
  for (size_t i = 0; i < S_NEAR; i++) {
    if (addr >= ac->near[i] && addr - ac->near[i] < best_d) {
      best_d = addr - ac->near[i];
      best_m = (uint8_t)(2 + i);
    }
  }
  size_t sm = addr % 768;
  if (ac->same[sm] == addr) {
    best_d = sm & 255U;
    best_m = (uint8_t)(6 + (sm >> 8));
  }
  ac_update(ac, addr);
  *out_val = best_d;
  return best_m;
}

static inline size_t ac_decode(AddrCache *restrict ac, uint8_t mode, size_t val, size_t here) {
  size_t addr;
  if (mode == 0) addr = val;
  else if (mode == 1) addr = (here >= val) ? (here - val) : 0;
  else if (mode < 6) addr = ac->near[mode - 2] + val;
  else addr = ac->same[((size_t)(mode - 6) * 256 + (val & 255U)) % 768];
  ac_update(ac, addr);
  return addr;
}

static void fill_windows(uint8_t *restrict src, uint8_t *restrict targ, uint64_t seed0) {
  uint64_t rng = seed0;
  for (size_t i = 0; i < WIN_LEN; i++) {
    rng = splitmix64(rng);
    src[i] = (uint8_t)((rng & 63ULL) + 48ULL);
  }
  size_t p = 0;
  while (p < WIN_LEN) {
    rng = splitmix64(rng);
    uint64_t m = rng & 7ULL;
    if (m < 5 && p + 64 <= WIN_LEN) {
      size_t sp = (size_t)(rng >> 4) % (WIN_LEN - 64);
      size_t ln = (size_t)((rng >> 20) & 31ULL) + 16;
      size_t cl = (p + ln <= WIN_LEN) ? ln : (WIN_LEN - p);
      memcpy(targ + p, src + sp, cl);
      p += cl;
    } else if (m == 5 && p + 24 <= WIN_LEN) {
      uint8_t ch = (uint8_t)((rng >> 8) & 63ULL);
      size_t ln = (size_t)((rng >> 16) & 15ULL) + 9;
      memset(targ + p, ch, ln);
      p += ln;
    } else {
      targ[p++] = (uint8_t)((rng >> 8) & 255ULL);
    }
  }
}

static inline size_t put_uvar(size_t v, uint8_t *restrict out, size_t op) {
  uint8_t stk[5];
  size_t sp = 0;
  stk[sp++] = (uint8_t)(v & 127U);
  v >>= 7;
  while (v > 0 && sp < 5) {
    stk[sp++] = (uint8_t)((v & 127U) | 128U);
    v >>= 7;
  }
  while (sp > 0) out[op++] = stk[--sp];
  return op;
}

static inline size_t get_uvar(const uint8_t *restrict buf, size_t lim, size_t *ip_io) {
  size_t v = 0, ip = *ip_io;
  for (size_t g = 0; g < 6 && ip < lim; g++) {
    size_t b = buf[ip++];
    v = (v << 7) | (b & 127U);
    if ((b & 128U) == 0) break;
  }
  *ip_io = ip;
  return v;
}

static size_t vcdiff_encode(const uint8_t *restrict src, const uint8_t *restrict targ,
                            uint32_t *restrict ht, uint8_t *restrict out, size_t cap) {
  memset(ht, 0xff, HT_SIZE * sizeof(uint32_t));
  for (size_t si = 0; si + 4 <= WIN_LEN; si += 8) {
    ht[h4(src[si], src[si + 1], src[si + 2], src[si + 3])] = (uint32_t)si;
  }
  AddrCache cache;
  memset(&cache, 0, sizeof(cache));
  size_t op = 0, p = 0;

  while (p < WIN_LEN && op + 20 <= cap) {
    size_t rlen = 1;
    uint8_t c0 = targ[p];
    while (p + rlen < WIN_LEN && rlen < 255 && targ[p + rlen] == c0) rlen++;
    if (rlen >= 8) {
      out[op++] = 0;
      op = put_uvar(rlen, out, op);
      out[op++] = c0;
      p += rlen;
      continue;
    }
    size_t matched_len = 0, matched_addr = 0;
    if (p + 4 <= WIN_LEN) {
      uint32_t cand = ht[h4(targ[p], targ[p + 1], targ[p + 2], targ[p + 3])];
      if (cand != 0xffffffffU) {
        size_t bo = (size_t)cand;
        if (bo + 4 <= WIN_LEN && src[bo] == targ[p] && src[bo + 1] == targ[p + 1] &&
            src[bo + 2] == targ[p + 2] && src[bo + 3] == targ[p + 3]) {
          size_t lim = (WIN_LEN - bo < WIN_LEN - p) ? (WIN_LEN - bo) : (WIN_LEN - p);
          if (lim > 255) lim = 255;
          size_t l = 4;
          while (l < lim && src[bo + l] == targ[p + l]) l++;
          matched_len = l;
          matched_addr = bo;
        }
      }
    }
    if (matched_len >= 6) {
      size_t aval = 0;
      uint8_t mode = ac_encode(&cache, matched_addr, WIN_LEN + p, &aval);
      out[op++] = (uint8_t)(2 + mode);
      op = put_uvar(matched_len, out, op);
      if (mode >= 6) out[op++] = (uint8_t)(aval & 255U);
      else op = put_uvar(aval, out, op);
      p += matched_len;
    } else {
      out[op++] = 1;
      out[op++] = targ[p++];
    }
  }
  return op;
}

static size_t vcdiff_decode(const uint8_t *restrict src, const uint8_t *restrict delta,
                            size_t dlen, uint8_t *restrict dst) {
  AddrCache cache;
  memset(&cache, 0, sizeof(cache));
  size_t ip = 0, op = 0;
  while (ip < dlen && op < WIN_LEN) {
    uint8_t code = delta[ip++];
    if (code == 0) {
      size_t ln = get_uvar(delta, dlen, &ip);
      if (ip < dlen) {
        uint8_t ch = delta[ip++];
        size_t n = (op + ln <= WIN_LEN) ? ln : (WIN_LEN - op);
        memset(dst + op, ch, n);
        op += n;
      }
    } else if (code == 1) {
      if (ip < dlen) dst[op++] = delta[ip++];
    } else {
      uint8_t mode = (uint8_t)(code - 2);
      size_t ln = get_uvar(delta, dlen, &ip);
      size_t aval = (mode >= 6) ? ((ip < dlen) ? delta[ip++] : 0) : get_uvar(delta, dlen, &ip);
      size_t addr = ac_decode(&cache, mode, aval, WIN_LEN + op);
      size_t avail = (addr < WIN_LEN) ? (WIN_LEN - addr) : 0;
      if (ln > avail) ln = avail;
      if (op + ln > WIN_LEN) ln = WIN_LEN - op;
      memcpy(dst + op, src + addr, ln);
      op += ln;
    }
  }
  return op;
}

int main(void) {
  uint8_t *src = (uint8_t *)malloc(WIN_LEN);
  uint8_t *targ = (uint8_t *)malloc(WIN_LEN);
  uint8_t *dst = (uint8_t *)malloc(WIN_LEN);
  uint8_t *delta = (uint8_t *)malloc(WIN_LEN * 2);
  uint32_t *ht = (uint32_t *)malloc(HT_SIZE * sizeof(uint32_t));

  uint64_t t0 = clock_ns();
  uint64_t acc = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    fill_windows(src, targ, 0x2727383849495a5aULL + (uint64_t)r * 0x9e3779b97f4a7c15ULL);
    size_t dlen = vcdiff_encode(src, targ, ht, delta, WIN_LEN * 2);
    size_t out_n = vcdiff_decode(src, delta, dlen, dst);
    uint64_t mis = 0, bh = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < WIN_LEN; i++) {
      if (dst[i] != targ[i]) mis++;
      bh = (bh ^ (uint64_t)dst[i]) * 0x100000001b3ULL;
    }
    acc = (acc ^ (uint64_t)dlen ^ ((uint64_t)out_n << 17) ^ bh ^ (mis << 40)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0068_vcdiff_window_delta checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(src);
  free(targ);
  free(dst);
  free(delta);
  free(ht);
  return 0;
}
