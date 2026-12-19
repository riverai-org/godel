#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { BUF_CAP = 512, N_FRAMES = 131072 };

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

static inline uint64_t decode_packet_number(uint64_t largest_pn, uint64_t truncated_pn, uint32_t pn_nbits) {
  uint64_t expected_pn = largest_pn + 1ULL;
  uint64_t pn_win = 1ULL << pn_nbits;
  uint64_t pn_hwin = pn_win >> 1;
  uint64_t pn_mask = pn_win - 1ULL;
  uint64_t candidate = (expected_pn & ~pn_mask) | (truncated_pn & pn_mask);
  if (candidate + pn_hwin <= expected_pn && candidate < (0x4000000000000000ULL - pn_win)) {
    candidate += pn_win;
  } else if (candidate > expected_pn + pn_hwin && candidate >= pn_win) {
    candidate -= pn_win;
  }
  return candidate;
}

typedef struct {
  uint8_t data[BUF_CAP];
  size_t pos;
  size_t len;
} QuicWireBuf;

static inline void write_varint(QuicWireBuf *restrict w, uint64_t v) {
  size_t p = w->len;
  uint8_t *restrict d = w->data;
  if (v < 64ULL) {
    d[p] = (uint8_t)v;
    w->len = p + 1;
  } else if (v < 16384ULL) {
    d[p] = (uint8_t)(0x40ULL | (v >> 8));
    d[p + 1] = (uint8_t)(v & 0xffULL);
    w->len = p + 2;
  } else if (v < 1073741824ULL) {
    d[p] = (uint8_t)(0x80ULL | (v >> 24));
    d[p + 1] = (uint8_t)((v >> 16) & 0xffULL);
    d[p + 2] = (uint8_t)((v >> 8) & 0xffULL);
    d[p + 3] = (uint8_t)(v & 0xffULL);
    w->len = p + 4;
  } else {
    uint64_t x = v & 0x3fffffffffffffffULL;
    d[p] = (uint8_t)(0xc0ULL | (x >> 56));
    d[p + 1] = (uint8_t)((x >> 48) & 0xffULL);
    d[p + 2] = (uint8_t)((x >> 40) & 0xffULL);
    d[p + 3] = (uint8_t)((x >> 32) & 0xffULL);
    d[p + 4] = (uint8_t)((x >> 24) & 0xffULL);
    d[p + 5] = (uint8_t)((x >> 16) & 0xffULL);
    d[p + 6] = (uint8_t)((x >> 8) & 0xffULL);
    d[p + 7] = (uint8_t)(x & 0xffULL);
    w->len = p + 8;
  }
}

static inline bool read_varint(QuicWireBuf *restrict w, uint64_t *restrict out) {
  size_t p = w->pos;
  if (p >= w->len) return false;
  const uint8_t *restrict d = w->data;
  uint64_t b0 = d[p];
  uint64_t prefix = b0 >> 6;
  if (prefix == 0ULL) {
    w->pos = p + 1;
    *out = b0 & 0x3fULL;
    return true;
  } else if (prefix == 1ULL) {
    if (p + 2 > w->len) return false;
    w->pos = p + 2;
    *out = ((b0 & 0x3fULL) << 8) | (uint64_t)d[p + 1];
    return true;
  } else if (prefix == 2ULL) {
    if (p + 4 > w->len) return false;
    w->pos = p + 4;
    *out = ((b0 & 0x3fULL) << 24) | ((uint64_t)d[p + 1] << 16) |
           ((uint64_t)d[p + 2] << 8) | (uint64_t)d[p + 3];
    return true;
  } else {
    if (p + 8 > w->len) return false;
    w->pos = p + 8;
    *out = ((b0 & 0x3fULL) << 56) | ((uint64_t)d[p + 1] << 48) |
           ((uint64_t)d[p + 2] << 40) | ((uint64_t)d[p + 3] << 32) |
           ((uint64_t)d[p + 4] << 24) | ((uint64_t)d[p + 5] << 16) |
           ((uint64_t)d[p + 6] << 8) | (uint64_t)d[p + 7];
    return true;
  }
}

static inline void encode_ack_frame(QuicWireBuf *restrict w, uint64_t largest, uint64_t delay,
                                    uint64_t first_r, const uint64_t *restrict gaps,
                                    const uint64_t *restrict ranges, size_t cnt) {
  w->pos = 0;
  w->len = 0;
  write_varint(w, 0x02ULL);
  write_varint(w, largest);
  write_varint(w, delay);
  write_varint(w, (uint64_t)cnt);
  write_varint(w, first_r);
  for (size_t i = 0; i < cnt; i++) {
    write_varint(w, gaps[i]);
    write_varint(w, ranges[i]);
  }
}

static inline uint64_t decode_ack_frame(QuicWireBuf *restrict w) {
  w->pos = 0;
  uint64_t ft, largest, delay, cnt, first_r;
  if (!read_varint(w, &ft) || ft != 0x02ULL) return 0ULL;
  if (!read_varint(w, &largest)) return 0ULL;
  if (!read_varint(w, &delay)) return 0ULL;
  if (!read_varint(w, &cnt)) return 0ULL;
  if (!read_varint(w, &first_r)) return 0ULL;
  uint64_t hi = largest;
  uint64_t lo = (hi >= first_r) ? (hi - first_r) : 0ULL;
  uint64_t acc = (hi ^ (lo << 7) ^ delay) * 0x100000001b3ULL;
  for (size_t i = 0; i < (size_t)cnt; i++) {
    uint64_t gap, rng_len;
    if (!read_varint(w, &gap) || !read_varint(w, &rng_len)) break;
    uint64_t step = gap + 2ULL;
    hi = (lo >= step) ? (lo - step) : 0ULL;
    lo = (hi >= rng_len) ? (hi - rng_len) : 0ULL;
    acc = (acc * 31ULL) ^ (hi + (lo << 5));
  }
  return acc;
}

int main(void) {
  QuicWireBuf wire = {0};
  uint64_t gaps[8], ranges[8];
  uint64_t rng = 0x72900729001c0729ULL;

  uint64_t t0 = clock_ns();
  uint64_t largest_pn = 100000ULL;
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < N_FRAMES; i++) {
    rng = splitmix64(rng);
    uint32_t nbits = (uint32_t)(((i & 3) + 1) * 8);
    uint64_t true_pn = largest_pn + 1ULL + (rng & 127ULL);
    uint64_t trunc_mask = (1ULL << nbits) - 1ULL;
    uint64_t decoded_pn = decode_packet_number(largest_pn, true_pn & trunc_mask, nbits);
    largest_pn = decoded_pn;

    size_t n_extra = 2 + ((size_t)(rng >> 8) & 5);
    for (size_t k = 0; k < n_extra; k++) {
      rng = splitmix64(rng);
      gaps[k] = rng & 255ULL;
      ranges[k] = (rng >> 8) & 16383ULL;
    }
    uint64_t delay = (rng >> 24) & 65535ULL;
    uint64_t first_r = (rng >> 40) & 1023ULL;
    encode_ack_frame(&wire, largest_pn, delay, first_r, gaps, ranges, n_extra);
    uint64_t wire_crc = 0;
    for (size_t b = 0; b < wire.len; b++) wire_crc = (wire_crc * 131ULL) ^ (uint64_t)wire.data[b];
    uint64_t dec = decode_ack_frame(&wire);
    checksum = (checksum ^ dec ^ wire_crc ^ decoded_pn) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0366_quic_varint_ack_codec checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
