#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { DYN_CAP = 64, MAX_TABLE_BYTES = 2048, HUFF_SYMS = 64 };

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

static inline void buf_push(ByteBuf *restrict b, uint8_t c) {
  if (b->len == b->cap) buf_reserve(b, 1);
  b->data[b->len++] = c;
}

static inline size_t sym_of_byte(uint8_t c) {
  if (c >= 'a' && c <= 'z') return (size_t)(c - 'a');
  if (c >= '0' && c <= '9') return 26 + (size_t)(c - '0');
  if (c == '/') return 36;
  if (c == '-') return 37;
  if (c == '.') return 38;
  if (c == ':') return 39;
  if (c == '_') return 40;
  if (c == '=') return 41;
  return 42 + ((size_t)c & 15U);
}

static inline uint8_t byte_of_sym(size_t sym) {
  if (sym < 26) return (uint8_t)('a' + sym);
  if (sym < 36) return (uint8_t)('0' + (sym - 26));
  if (sym == 36) return '/';
  if (sym == 37) return '-';
  if (sym == 38) return '.';
  if (sym == 39) return ':';
  if (sym == 40) return '_';
  if (sym == 41) return '=';
  return (uint8_t)('A' + (sym - 42));
}

typedef struct {
  uint32_t codes[HUFF_SYMS];
  uint8_t bits[HUFF_SYMS];
  uint8_t dec_sym[512];
  uint8_t dec_len[512];
} HuffCodec;

static void huff_build(HuffCodec *restrict hc) {
  memset(hc, 0, sizeof(*hc));
  uint32_t cur_code = 0;
  uint8_t prev_len = 5;
  for (size_t s = 0; s < HUFF_SYMS; s++) {
    uint8_t blen = (s < 8) ? 5 : (s < 24) ? 6 : (s < 56) ? 7 : 8;
    if (blen > prev_len) { cur_code <<= (blen - prev_len); prev_len = blen; }
    hc->codes[s] = cur_code;
    hc->bits[s] = blen;
    unsigned shift = 9U - blen;
    size_t base = (size_t)cur_code << shift;
    size_t span = (size_t)1U << shift;
    for (size_t k = 0; k < span; k++) {
      hc->dec_sym[base + k] = (uint8_t)s;
      hc->dec_len[base + k] = blen;
    }
    cur_code++;
  }
}

static void huff_encode(const HuffCodec *restrict hc, const uint8_t *restrict src,
                        size_t slen, ByteBuf *restrict out) {
  out->len = 0;
  uint64_t bitbuf = 0;
  uint32_t nbits = 0;
  for (size_t i = 0; i < slen; i++) {
    size_t sym = sym_of_byte(src[i]);
    uint32_t blen = hc->bits[sym];
    bitbuf = (bitbuf << blen) | hc->codes[sym];
    nbits += blen;
    while (nbits >= 8) {
      nbits -= 8;
      buf_push(out, (uint8_t)((bitbuf >> nbits) & 0xffULL));
    }
  }
  if (nbits > 0) {
    uint32_t pad = 8 - nbits;
    buf_push(out, (uint8_t)(((bitbuf << pad) | ((1ULL << pad) - 1ULL)) & 0xffULL));
  }
}

static void huff_decode(const HuffCodec *restrict hc, const uint8_t *restrict src,
                        size_t pos0, size_t blen, ByteBuf *restrict out) {
  out->len = 0;
  uint64_t bitbuf = 0;
  uint32_t nbits = 0;
  size_t i = 0;
  while (i < blen || nbits >= 5) {
    while (nbits < 9 && i < blen) {
      bitbuf = (bitbuf << 8) | src[pos0 + i++];
      nbits += 8;
    }
    if (nbits < 5) break;
    size_t top9 = (nbits >= 9) ? (size_t)((bitbuf >> (nbits - 9)) & 0x1ffULL)
                               : (size_t)((bitbuf << (9 - nbits)) & 0x1ffULL);
    uint32_t clen = hc->dec_len[top9];
    if (clen == 0 || clen > nbits) break;
    buf_push(out, byte_of_sym(hc->dec_sym[top9]));
    nbits -= clen;
  }
}

static void enc_pref_int(ByteBuf *restrict out, uint32_t pbits, uint8_t pmask, size_t val) {
  size_t max_p = ((size_t)1U << pbits) - 1U;
  if (val < max_p) {
    buf_push(out, (uint8_t)(pmask | (uint8_t)val));
  } else {
    buf_push(out, (uint8_t)(pmask | (uint8_t)max_p));
    size_t v = val - max_p;
    while (v >= 128) { buf_push(out, (uint8_t)((v & 127U) | 128U)); v >>= 7; }
    buf_push(out, (uint8_t)v);
  }
}

static inline size_t dec_pref_int(const uint8_t *restrict src, size_t n,
                                  size_t *restrict pos_p, uint32_t pbits) {
  size_t pos = *pos_p;
  if (pos >= n) return 0;
  size_t max_p = ((size_t)1U << pbits) - 1U;
  size_t v = src[pos++] & max_p;
  if (v < max_p) { *pos_p = pos; return v; }
  uint32_t shift = 0;
  while (pos < n && shift < 28) {
    size_t b = src[pos++];
    v += (b & 127U) << shift;
    if ((b & 128U) == 0) break;
    shift += 7;
  }
  *pos_p = pos;
  return v;
}

typedef struct {
  uint64_t hashes[DYN_CAP];
  size_t sizes[DYN_CAP];
  size_t head, count, bytes;
} DynTable;

static void dyn_insert(DynTable *restrict t, uint64_t eh, size_t esz) {
  while (t->count > 0 && (t->bytes + esz > MAX_TABLE_BYTES || t->count == DYN_CAP)) {
    size_t tail = (t->head + DYN_CAP - t->count) & (DYN_CAP - 1);
    t->bytes -= t->sizes[tail];
    t->count--;
  }
  if (esz <= MAX_TABLE_BYTES) {
    t->hashes[t->head] = eh;
    t->sizes[t->head] = esz;
    t->head = (t->head + 1) & (DYN_CAP - 1);
    t->count++;
    t->bytes += esz;
  }
}

static inline uint64_t dyn_lookup(const DynTable *restrict t, size_t rel) {
  if (rel == 0 || rel > t->count) return 0;
  return t->hashes[(t->head + DYN_CAP - rel) & (DYN_CAP - 1)];
}

static uint64_t run_hpack_round(const HuffCodec *restrict hc, size_t n_headers, uint64_t seed,
                                ByteBuf *restrict wire, ByteBuf *restrict htmp, ByteBuf *restrict dtmp) {
  wire->len = 0;
  DynTable enc_tab; memset(&enc_tab, 0, sizeof(enc_tab));
  uint64_t rng = seed;
  uint8_t val_buf[32];
  for (size_t i = 0; i < n_headers; i++) {
    rng = splitmix64(rng);
    if ((i & 3) == 0 && enc_tab.count > 0) {
      size_t rel = ((size_t)rng % enc_tab.count) + 1;
      enc_pref_int(wire, 7, 0x80, 61 + rel);
    } else {
      size_t name_idx = ((size_t)rng & 31U) + 1;
      enc_pref_int(wire, 6, 0x40, name_idx);
      size_t vlen = 10 + ((size_t)(rng >> 8) & 15U);
      for (size_t k = 0; k < vlen; k++) {
        val_buf[k] = byte_of_sym(((size_t)(rng >> ((k & 7U) * 6U)) + i + k) & 39U);
      }
      huff_encode(hc, val_buf, vlen, htmp);
      enc_pref_int(wire, 7, 0x80, htmp->len);
      buf_reserve(wire, htmp->len);
      memcpy(wire->data + wire->len, htmp->data, htmp->len);
      wire->len += htmp->len;
      uint64_t eh = fnv_mix(0xcbf29ce484222325ULL, name_idx);
      for (size_t k = 0; k < vlen; k++) eh = fnv_mix(eh, val_buf[k]);
      dyn_insert(&enc_tab, eh, 32 + 8 + vlen);
    }
  }
  DynTable dec_tab; memset(&dec_tab, 0, sizeof(dec_tab));
  size_t pos = 0, wlen = wire->len;
  uint64_t acc = 0xcbf29ce484222325ULL;
  while (pos < wlen) {
    uint8_t b = wire->data[pos];
    if (b & 0x80) {
      size_t idx = dec_pref_int(wire->data, wlen, &pos, 7);
      uint64_t h = (idx > 61) ? dyn_lookup(&dec_tab, idx - 61) : (uint64_t)idx;
      acc = fnv_mix(acc, h);
    } else {
      size_t nidx = dec_pref_int(wire->data, wlen, &pos, 6);
      size_t hlen = dec_pref_int(wire->data, wlen, &pos, 7);
      size_t end = (pos + hlen <= wlen) ? pos + hlen : wlen;
      huff_decode(hc, wire->data, pos, end - pos, dtmp);
      uint64_t eh = fnv_mix(0xcbf29ce484222325ULL, nidx);
      for (size_t k = 0; k < dtmp->len; k++) eh = fnv_mix(eh, dtmp->data[k]);
      dyn_insert(&dec_tab, eh, 32 + 8 + dtmp->len);
      acc = fnv_mix(acc, eh);
      pos = end;
    }
  }
  return fnv_mix(acc, (uint64_t)wlen ^ (uint64_t)dec_tab.bytes);
}

int main(void) {
  HuffCodec hc;
  huff_build(&hc);
  ByteBuf wire = { (uint8_t *)malloc(400000), 0, 400000 };
  ByteBuf htmp = { (uint8_t *)malloc(64), 0, 64 };
  ByteBuf dtmp = { (uint8_t *)malloc(64), 0, 64 };
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 6; r++) {
    checksum = fnv_mix(checksum, run_hpack_round(&hc, 25000, 0x2140a9ac75410001ULL + (uint64_t)r, &wire, &htmp, &dtmp));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0102_hpack_huffman_codec checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(wire.data); free(htmp.data); free(dtmp.data);
  return 0;
}
