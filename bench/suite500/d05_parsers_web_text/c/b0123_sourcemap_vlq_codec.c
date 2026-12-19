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

typedef struct { uint8_t enc[64], dec[128]; } VlqCodec;

typedef struct { uint8_t *data; size_t len, cap; } ByteBuf;

static inline void buf_reserve(ByteBuf *restrict b, size_t extra) {
  if (b->len + extra <= b->cap) return;
  size_t nc = b->cap ? b->cap * 2 : 1024;
  while (nc < b->len + extra) nc *= 2;
  b->data = (uint8_t *)realloc(b->data, nc);
  b->cap = nc;
}

static void vlq_build(VlqCodec *restrict c) {
  const char *s = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  memset(c->dec, 255, 128);
  for (size_t i = 0; i < 64; i++) { c->enc[i] = (uint8_t)s[i]; c->dec[(uint8_t)s[i]] = (uint8_t)i; }
}

static inline void encode_vlq(const VlqCodec *restrict c, int32_t v, ByteBuf *restrict out) {
  buf_reserve(out, 8);
  uint32_t u = (v < 0) ? (((uint32_t)(-v) << 1) | 1U) : ((uint32_t)v << 1);
  do {
    uint32_t dig = u & 31U;
    u >>= 5;
    if (u) dig |= 32U;
    out->data[out->len++] = c->enc[dig];
  } while (u);
}

static inline int32_t decode_vlq(const VlqCodec *restrict c, const uint8_t *restrict src,
                                 size_t n, size_t *restrict pos_p) {
  size_t pos = *pos_p;
  uint32_t res = 0, shift = 0;
  while (pos < n && shift < 30) {
    uint32_t d = c->dec[src[pos++]];
    res |= (d & 31U) << shift;
    if ((d & 32U) == 0) break;
    shift += 5;
  }
  *pos_p = pos;
  int32_t mag = (int32_t)(res >> 1);
  return (res & 1U) ? -mag : mag;
}

static void encode_mappings(const VlqCodec *restrict c, size_t n_lines, size_t segs_per_line,
                            uint64_t seed, ByteBuf *restrict out) {
  out->len = 0;
  uint64_t rng = seed;
  int32_t prev_src = 0, prev_oline = 0, prev_ocol = 0, prev_name = 0;
  for (size_t line = 0; line < n_lines; line++) {
    if (line > 0) { buf_reserve(out, 1); out->data[out->len++] = ';'; }
    int32_t prev_gcol = 0;
    for (size_t seg = 0; seg < segs_per_line; seg++) {
      if (seg > 0) { buf_reserve(out, 1); out->data[out->len++] = ','; }
      rng = splitmix64(rng);
      int32_t gcol = prev_gcol + 1 + (int32_t)(rng & 31ULL);
      int32_t src_i = (int32_t)((rng >> 6) & 15ULL);
      int32_t oline = (int32_t)line * 2 + (int32_t)((rng >> 12) & 7ULL) - 3;
      int32_t ocol = (int32_t)((rng >> 16) & 127ULL);
      encode_vlq(c, gcol - prev_gcol, out);
      encode_vlq(c, src_i - prev_src, out);
      encode_vlq(c, oline - prev_oline, out);
      encode_vlq(c, ocol - prev_ocol, out);
      prev_gcol = gcol; prev_src = src_i; prev_oline = oline; prev_ocol = ocol;
      if (((rng >> 24) & 3ULL) == 0) {
        int32_t name_i = (int32_t)((rng >> 26) & 255ULL);
        encode_vlq(c, name_i - prev_name, out);
        prev_name = name_i;
      }
    }
  }
}

static uint64_t decode_mappings(const VlqCodec *restrict c, const uint8_t *restrict src, size_t n) {
  size_t pos = 0;
  int32_t gen_line = 0, gen_col = 0, src_idx = 0, orig_line = 0, orig_col = 0, name_idx = 0;
  uint64_t seg_cnt = 0, acc = 0xcbf29ce484222325ULL;
  while (pos < n) {
    uint8_t ch = src[pos];
    if (ch == ';') { gen_line++; gen_col = 0; pos++; continue; }
    if (ch == ',') { pos++; continue; }
    gen_col += decode_vlq(c, src, n, &pos);
    if (pos < n && src[pos] != ',' && src[pos] != ';') {
      src_idx += decode_vlq(c, src, n, &pos);
      orig_line += decode_vlq(c, src, n, &pos);
      orig_col += decode_vlq(c, src, n, &pos);
      if (pos < n && src[pos] != ',' && src[pos] != ';') {
        name_idx += decode_vlq(c, src, n, &pos);
      }
    }
    seg_cnt++;
    acc = fnv_mix(acc, ((uint64_t)(int64_t)gen_line << 32) ^ ((uint64_t)(int64_t)gen_col << 20)
                     ^ ((uint64_t)(int64_t)src_idx << 12) ^ (uint64_t)(int64_t)orig_line
                     ^ (uint64_t)(int64_t)orig_col ^ (uint64_t)(int64_t)name_idx);
  }
  return fnv_mix(acc, seg_cnt);
}

int main(void) {
  VlqCodec codec;
  vlq_build(&codec);
  ByteBuf wire = { (uint8_t *)malloc(2000000), 0, 2000000 };
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 4; r++) {
    encode_mappings(&codec, 10000, 12, 0x2470a19000000001ULL + (uint64_t)r, &wire);
    checksum = fnv_mix(checksum, decode_mappings(&codec, wire.data, wire.len) ^ (uint64_t)wire.len);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0123_sourcemap_vlq_codec checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(wire.data);
  return 0;
}
