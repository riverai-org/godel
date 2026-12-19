#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { OBJ_LEN = 131072, ROUNDS = 18, HT_SIZE = 16384, HT_MASK = 16383 };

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

static inline uint32_t read_u32(const uint8_t *restrict buf, size_t p) {
  uint32_t v;
  memcpy(&v, buf + p, 4);
  return v;
}

static inline size_t h4(uint32_t v) {
  return (size_t)((v * 2654435761U) >> 18) & HT_MASK;
}

static void fill_versions(uint8_t *restrict base, uint8_t *restrict targ, uint64_t seed0) {
  uint64_t rng = seed0;
  for (size_t i = 0; i < OBJ_LEN; i++) {
    rng = splitmix64(rng);
    base[i] = (uint8_t)((rng & 63ULL) + 32ULL);
  }
  size_t p = 0;
  while (p < OBJ_LEN) {
    rng = splitmix64(rng);
    if ((rng & 7ULL) < 6 && p + 128 <= OBJ_LEN) {
      size_t sp = (size_t)(rng >> 4) % (OBJ_LEN - 128);
      size_t ln = (size_t)((rng >> 20) & 95ULL) + 32;
      size_t cl = (p + ln <= OBJ_LEN) ? ln : (OBJ_LEN - p);
      memcpy(targ + p, base + sp, cl);
      p += cl;
    } else {
      size_t ln = (p + 19 <= OBJ_LEN) ? 19 : (OBJ_LEN - p);
      for (size_t k = 0; k < ln; k++) {
        rng = splitmix64(rng);
        targ[p + k] = (uint8_t)(rng & 255ULL);
      }
      p += ln;
    }
  }
}

static size_t emit_varint(size_t v, uint8_t *restrict out, size_t op) {
  while (v >= 128) {
    out[op++] = (uint8_t)((v & 127U) | 128U);
    v >>= 7;
  }
  out[op++] = (uint8_t)(v & 127U);
  return op;
}

static size_t emit_copy_op(size_t off, size_t len0, uint8_t *restrict out, size_t op0) {
  size_t sz = (len0 == 0x10000) ? 0 : len0;
  uint8_t cmd = 0x80;
  size_t op = op0 + 1;
  if (off & 0xffU) { cmd |= 0x01; out[op++] = (uint8_t)(off & 0xffU); }
  if ((off >> 8) & 0xffU) { cmd |= 0x02; out[op++] = (uint8_t)((off >> 8) & 0xffU); }
  if ((off >> 16) & 0xffU) { cmd |= 0x04; out[op++] = (uint8_t)((off >> 16) & 0xffU); }
  if ((off >> 24) & 0xffU) { cmd |= 0x08; out[op++] = (uint8_t)((off >> 24) & 0xffU); }
  if (sz & 0xffU) { cmd |= 0x10; out[op++] = (uint8_t)(sz & 0xffU); }
  if ((sz >> 8) & 0xffU) { cmd |= 0x20; out[op++] = (uint8_t)((sz >> 8) & 0xffU); }
  if ((sz >> 16) & 0xffU) { cmd |= 0x40; out[op++] = (uint8_t)((sz >> 16) & 0xffU); }
  out[op0] = cmd;
  return op;
}

static size_t delta_encode(const uint8_t *restrict base, const uint8_t *restrict targ,
                           uint32_t *restrict ht, uint8_t *restrict out, size_t cap) {
  memset(ht, 0xff, HT_SIZE * sizeof(uint32_t));
  for (size_t bi = 0; bi + 4 <= OBJ_LEN; bi += 16) ht[h4(read_u32(base, bi))] = (uint32_t)bi;
  size_t op = emit_varint(OBJ_LEN, out, 0);
  op = emit_varint(OBJ_LEN, out, op);
  size_t ip = 0, lit_start = 0;

  while (ip < OBJ_LEN && op + 16 <= cap) {
    size_t best_off = 0, best_len = 0;
    if (ip + 4 <= OBJ_LEN) {
      uint32_t cand = ht[h4(read_u32(targ, ip))];
      if (cand != 0xffffffffU) {
        size_t bo = (size_t)cand;
        if (bo + 4 <= OBJ_LEN && read_u32(base, bo) == read_u32(targ, ip)) {
          size_t lim = (OBJ_LEN - bo < OBJ_LEN - ip) ? (OBJ_LEN - bo) : (OBJ_LEN - ip);
          if (lim > 65536) lim = 65536;
          size_t l = 4;
          while (l < lim && base[bo + l] == targ[ip + l]) l++;
          best_off = bo;
          best_len = l;
        }
      }
    }
    if (best_len >= 8) {
      while (lit_start < ip && op + 130 <= cap) {
        size_t chunk = (ip - lit_start > 127) ? 127 : (ip - lit_start);
        out[op++] = (uint8_t)chunk;
        memcpy(out + op, targ + lit_start, chunk);
        op += chunk;
        lit_start += chunk;
      }
      op = emit_copy_op(best_off, best_len, out, op);
      ip += best_len;
      lit_start = ip;
    } else {
      ip++;
    }
  }
  while (lit_start < OBJ_LEN && op + 130 <= cap) {
    size_t chunk = (OBJ_LEN - lit_start > 127) ? 127 : (OBJ_LEN - lit_start);
    out[op++] = (uint8_t)chunk;
    memcpy(out + op, targ + lit_start, chunk);
    op += chunk;
    lit_start += chunk;
  }
  return op;
}

static size_t delta_apply(const uint8_t *restrict base, const uint8_t *restrict delta,
                          size_t dlen, uint8_t *restrict dst) {
  size_t ip = 0;
  for (int h = 0; h < 2; h++) {
    while (ip < dlen && (delta[ip++] & 0x80U) != 0U) {}
  }
  size_t op = 0;
  while (ip < dlen && op < OBJ_LEN) {
    uint8_t cmd = delta[ip++];
    if (cmd & 0x80U) {
      size_t off = 0, sz = 0;
      if ((cmd & 0x01U) && ip < dlen) off |= (size_t)delta[ip++];
      if ((cmd & 0x02U) && ip < dlen) off |= (size_t)delta[ip++] << 8;
      if ((cmd & 0x04U) && ip < dlen) off |= (size_t)delta[ip++] << 16;
      if ((cmd & 0x08U) && ip < dlen) off |= (size_t)delta[ip++] << 24;
      if ((cmd & 0x10U) && ip < dlen) sz |= (size_t)delta[ip++];
      if ((cmd & 0x20U) && ip < dlen) sz |= (size_t)delta[ip++] << 8;
      if ((cmd & 0x40U) && ip < dlen) sz |= (size_t)delta[ip++] << 16;
      if (sz == 0) sz = 0x10000;
      size_t avail = (off < OBJ_LEN) ? (OBJ_LEN - off) : 0;
      if (sz > avail) sz = avail;
      if (op + sz > OBJ_LEN) sz = OBJ_LEN - op;
      memcpy(dst + op, base + off, sz);
      op += sz;
    } else if (cmd > 0) {
      size_t n = (size_t)cmd;
      if (ip + n > dlen) n = dlen - ip;
      if (op + n > OBJ_LEN) n = OBJ_LEN - op;
      memcpy(dst + op, delta + ip, n);
      ip += n;
      op += n;
    }
  }
  return op;
}

int main(void) {
  uint8_t *base = (uint8_t *)malloc(OBJ_LEN);
  uint8_t *targ = (uint8_t *)malloc(OBJ_LEN);
  uint8_t *dst = (uint8_t *)malloc(OBJ_LEN);
  uint8_t *delta = (uint8_t *)malloc(OBJ_LEN * 2);
  uint32_t *ht = (uint32_t *)malloc(HT_SIZE * sizeof(uint32_t));

  uint64_t t0 = clock_ns();
  uint64_t acc = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    fill_versions(base, targ, 0x2626373748485959ULL + (uint64_t)r * 0x9e3779b97f4a7c15ULL);
    size_t dlen = delta_encode(base, targ, ht, delta, OBJ_LEN * 2);
    size_t out_n = delta_apply(base, delta, dlen, dst);
    uint64_t mis = 0, bh = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < OBJ_LEN; i++) {
      if (dst[i] != targ[i]) mis++;
      bh = (bh ^ (uint64_t)dst[i]) * 0x100000001b3ULL;
    }
    acc = (acc ^ (uint64_t)dlen ^ ((uint64_t)out_n << 17) ^ bh ^ (mis << 40)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0067_packfile_ofs_delta checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(base);
  free(targ);
  free(dst);
  free(delta);
  free(ht);
  return 0;
}
