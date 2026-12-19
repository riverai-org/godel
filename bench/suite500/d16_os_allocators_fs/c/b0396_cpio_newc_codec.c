#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Suite500 D16 (`b0396_cpio_newc_codec`): SVR4 CPIO `newc` (`070701`) archive encoder & decoder. */

enum {
  HDR_LEN = 110,
  N_FILES = 96,
  ARCHIVE_CAP = 262144,
  ROUNDS = 84
};

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t splitmix64(uint64_t x) {
  uint64_t z = x + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline uint8_t hex_digit(uint32_t v) {
  uint8_t d = (uint8_t)(v & 15U);
  return (d < 10) ? (uint8_t)('0' + d) : (uint8_t)('A' + (d - 10));
}

static inline uint32_t hex_val(uint8_t ch) {
  if (ch >= '0' && ch <= '9') return (uint32_t)(ch - '0');
  if (ch >= 'A' && ch <= 'F') return (uint32_t)(ch - 'A') + 10U;
  if (ch >= 'a' && ch <= 'f') return (uint32_t)(ch - 'a') + 10U;
  return 0;
}

static inline void write_hex8(uint8_t *restrict buf, size_t off, uint32_t v) {
  for (size_t i = 0; i < 8; i++) buf[off + i] = hex_digit(v >> (uint32_t)((7 - i) * 4));
}

static inline uint32_t parse_hex8(const uint8_t *restrict buf, size_t off) {
  uint32_t acc = 0;
  for (size_t i = 0; i < 8; i++) acc = (acc << 4) | hex_val(buf[off + i]);
  return acc;
}

static inline size_t align4(size_t x) { return (x + 3) & ~(size_t)3; }

static void write_hdr(uint8_t *restrict buf, size_t pos, uint32_t ino, uint32_t mode,
                      uint32_t fsize, uint32_t namesize, uint32_t mtime) {
  memcpy(buf + pos, "070701", 6);
  write_hex8(buf, pos + 6, ino);
  write_hex8(buf, pos + 14, mode);
  write_hex8(buf, pos + 22, 0);
  write_hex8(buf, pos + 30, 0);
  write_hex8(buf, pos + 38, 1);
  write_hex8(buf, pos + 46, mtime);
  write_hex8(buf, pos + 54, fsize);
  write_hex8(buf, pos + 62, 3);
  write_hex8(buf, pos + 70, 1);
  write_hex8(buf, pos + 78, 0);
  write_hex8(buf, pos + 86, 0);
  write_hex8(buf, pos + 94, namesize);
  write_hex8(buf, pos + 102, 0);
}

static size_t cpio_encode_all(uint8_t *restrict buf, uint64_t seed) {
  static const char tmpl[] = "initrd/bin/mod_000.ko";
  const size_t tlen = sizeof(tmpl) - 1;
  const size_t nlen = tlen + 1;
  size_t pos = 0;
  uint64_t rng = seed;
  for (size_t f = 0; f < N_FILES; f++) {
    rng = splitmix64(rng);
    size_t fsize = ((size_t)(rng >> 8) & 1535U) + 48;
    if (pos + align4(HDR_LEN + nlen) + align4(fsize) + 256 > ARCHIVE_CAP) break;
    write_hdr(buf, pos, (uint32_t)(f + 100), 0x81a4U, (uint32_t)fsize, (uint32_t)nlen,
              1700000000U + (uint32_t)f * 13U);
    pos += HDR_LEN;
    memcpy(buf + pos, tmpl, tlen);
    buf[pos + 15] = (uint8_t)('0' + ((f / 100) % 10));
    buf[pos + 16] = (uint8_t)('0' + ((f / 10) % 10));
    buf[pos + 17] = (uint8_t)('0' + (f % 10));
    buf[pos + tlen] = 0;
    size_t name_end = align4(pos + nlen);
    for (size_t k = pos + nlen; k < name_end; k++) buf[k] = 0;
    pos = name_end;
    uint8_t b = (uint8_t)(rng & 0xffULL);
    for (size_t i = 0; i < fsize; i++) {
      b = (uint8_t)((uint8_t)(b * 41U) + (uint8_t)(((uint8_t)i) ^ 0x69U));
      buf[pos + i] = b;
    }
    size_t data_end = align4(pos + fsize);
    for (size_t k = pos + fsize; k < data_end; k++) buf[k] = 0;
    pos = data_end;
  }
  static const char tr[] = "TRAILER!!!";
  const size_t trlen = sizeof(tr) - 1;
  write_hdr(buf, pos, 0, 0, 0, (uint32_t)(trlen + 1), 0);
  pos += HDR_LEN;
  memcpy(buf + pos, tr, trlen);
  buf[pos + trlen] = 0;
  size_t end = align4(pos + trlen + 1);
  for (size_t k = pos + trlen + 1; k < end; k++) buf[k] = 0;
  return end;
}

static uint64_t cpio_decode_and_verify(const uint8_t *restrict buf, size_t len) {
  size_t pos = 0;
  uint64_t files = 0, total_sz = 0, hash = 0xcbf29ce484222325ULL;
  while (pos + HDR_LEN <= len) {
    if (memcmp(buf + pos, "070701", 6) != 0) return 0xbad0001ULL;
    uint32_t ino = parse_hex8(buf, pos + 6);
    uint32_t mode = parse_hex8(buf, pos + 14);
    uint32_t mtime = parse_hex8(buf, pos + 46);
    size_t fsize = parse_hex8(buf, pos + 54);
    size_t nsize = parse_hex8(buf, pos + 94);
    pos += HDR_LEN;
    if (pos + nsize > len) break;
    if (nsize == 11 && memcmp(buf + pos, "TRAILER!!!", 10) == 0) break;
    uint64_t name_h = 0;
    for (size_t k = 0; k < nsize; k++) name_h = name_h * 31ULL + (uint64_t)buf[pos + k];
    pos = align4(pos + nsize);
    if (pos + fsize > len) break;
    uint64_t data_h = 0;
    for (size_t k = 0; k < fsize; k++) data_h = (data_h ^ (uint64_t)buf[pos + k]) * 0x100000001b3ULL;
    pos = align4(pos + fsize);
    files++;
    total_sz += (uint64_t)fsize;
    hash = (hash ^ data_h ^ name_h ^ ((uint64_t)ino << 16) ^ (uint64_t)mode ^ (uint64_t)mtime) *
           0x100000001b3ULL;
  }
  return hash ^ (files << 32) ^ total_sz;
}

int main(void) {
  uint8_t *buf = (uint8_t *)malloc(ARCHIVE_CAP);
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x7860123456789abcULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    size_t len = cpio_encode_all(buf, 0x78600001ULL + (uint64_t)r * 0x9e3779b9ULL);
    uint64_t h = cpio_decode_and_verify(buf, len);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0396_cpio_newc_codec checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(buf);
  return 0;
}
