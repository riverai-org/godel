#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Suite500 D16 (`b0395_tar_ustar_codec`): POSIX Tar USTAR archive encoder and verifier. */

enum {
  BLK = 512,
  N_FILES = 64,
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

static inline void write_octal(uint8_t *restrict buf, size_t off, size_t width, uint64_t val) {
  buf[off + width - 1] = 0;
  for (size_t i = width - 1; i > 0; i--) {
    buf[off + i - 1] = (uint8_t)('0' + (val & 7ULL));
    val >>= 3;
  }
}

static inline uint64_t parse_octal(const uint8_t *restrict buf, size_t off, size_t width) {
  uint64_t acc = 0;
  for (size_t i = 0; i < width; i++) {
    uint8_t ch = buf[off + i];
    if (ch == 0 || ch == ' ') {
      if (acc > 0) break;
      continue;
    }
    if (ch >= '0' && ch <= '7') acc = (acc << 3) | (uint64_t)(ch - '0');
  }
  return acc;
}

static size_t tar_encode_all(uint8_t *restrict buf, uint64_t seed) {
  static const uint8_t pref[18] = "pkg00/file0000.dat";
  size_t pos = 0;
  uint64_t rng = seed;
  for (size_t f = 0; f < N_FILES; f++) {
    rng = splitmix64(rng);
    size_t fsize = ((size_t)(rng >> 8) & 2047U) + 64;
    size_t blocks_needed = 1 + ((fsize + BLK - 1) / BLK);
    if (pos + (blocks_needed + 2) * BLK > ARCHIVE_CAP) break;
    memset(buf + pos, 0, BLK);
    memcpy(buf + pos, pref, 18);
    buf[pos + 3] = (uint8_t)('0' + ((f / 10) % 10));
    buf[pos + 4] = (uint8_t)('0' + (f % 10));
    uint32_t fid = (uint32_t)(rng >> 20);
    buf[pos + 10] = (uint8_t)('0' + ((fid / 1000U) % 10U));
    buf[pos + 11] = (uint8_t)('0' + ((fid / 100U) % 10U));
    buf[pos + 12] = (uint8_t)('0' + ((fid / 10U) % 10U));
    buf[pos + 13] = (uint8_t)('0' + (fid % 10U));
    write_octal(buf, pos + 100, 8, 420ULL);
    write_octal(buf, pos + 108, 8, 1000ULL);
    write_octal(buf, pos + 116, 8, 1000ULL);
    write_octal(buf, pos + 124, 12, (uint64_t)fsize);
    write_octal(buf, pos + 136, 12, 1700000000ULL + (uint64_t)f * 17ULL);
    memset(buf + pos + 148, ' ', 8);
    buf[pos + 156] = '0';
    memcpy(buf + pos + 257, "ustar", 5);
    buf[pos + 263] = '0';
    buf[pos + 264] = '0';
    uint64_t cksum = 0;
    for (size_t k = 0; k < BLK; k++) cksum += (uint64_t)buf[pos + k];
    write_octal(buf, pos + 148, 7, cksum);
    buf[pos + 155] = ' ';
    pos += BLK;
    uint8_t b = (uint8_t)(rng & 0xffULL);
    for (size_t i = 0; i < fsize; i++) {
      b = (uint8_t)((uint8_t)(b * 53U) + (uint8_t)(((uint8_t)i) ^ 0x3cU));
      buf[pos + i] = b;
    }
    size_t padded = (fsize + BLK - 1) & ~(size_t)(BLK - 1);
    if (padded > fsize) memset(buf + pos + fsize, 0, padded - fsize);
    pos += padded;
  }
  memset(buf + pos, 0, 2 * BLK);
  return pos + 2 * BLK;
}

static uint64_t tar_decode_and_verify(const uint8_t *restrict buf, size_t len) {
  size_t pos = 0;
  uint64_t files_ok = 0, total_bytes = 0, hash = 0xcbf29ce484222325ULL;
  while (pos + BLK <= len) {
    bool all_zero = true;
    for (size_t k = 0; k < BLK; k++) {
      if (buf[pos + k] != 0) { all_zero = false; break; }
    }
    if (all_zero) break;
    uint64_t stored = parse_octal(buf, pos + 148, 8);
    uint64_t calc = 0;
    for (size_t k = 0; k < BLK; k++) {
      calc += (k >= 148 && k < 156) ? (uint64_t)' ' : (uint64_t)buf[pos + k];
    }
    if (calc != stored) return 0xbadc0deULL;
    size_t fsize = (size_t)parse_octal(buf, pos + 124, 12);
    uint64_t mtime = parse_octal(buf, pos + 136, 12);
    uint64_t name_h = 0;
    for (size_t k = 0; k < 18; k++) name_h = name_h * 31ULL + (uint64_t)buf[pos + k];
    pos += BLK;
    if (pos + fsize > len) break;
    uint64_t data_h = 0;
    for (size_t k = 0; k < fsize; k++) data_h = (data_h ^ (uint64_t)buf[pos + k]) * 0x100000001b3ULL;
    hash = (hash ^ data_h ^ name_h ^ mtime) * 0x100000001b3ULL;
    files_ok++;
    total_bytes += (uint64_t)fsize;
    pos += (fsize + BLK - 1) & ~(size_t)(BLK - 1);
  }
  return hash ^ (files_ok << 32) ^ total_bytes;
}

int main(void) {
  uint8_t *buf = (uint8_t *)malloc(ARCHIVE_CAP);
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x7850123456789abcULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    size_t len = tar_encode_all(buf, 0x78500001ULL + (uint64_t)r * 0x9e3779b9ULL);
    uint64_t h = tar_decode_and_verify(buf, len);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0395_tar_ustar_codec checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(buf);
  return 0;
}
