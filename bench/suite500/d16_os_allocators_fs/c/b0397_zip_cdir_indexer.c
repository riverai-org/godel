#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Suite500 D16 (`b0397_zip_cdir_indexer`): ZIP Central Directory indexer and CRC-32 verifier. */

enum {
  N_FILES = 128,
  BUF_CAP = 262144,
  HT_CAP = 256,
  HT_MASK = 255,
  ROUNDS = 36
};

static const uint32_t SIG_LFH = 0x04034b50U;
static const uint32_t SIG_CDH = 0x02014b50U;
static const uint32_t SIG_EOCD = 0x06054b50U;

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

static inline void put_le16(uint8_t *restrict b, size_t off, uint16_t v) {
  b[off] = (uint8_t)(v & 0xffU);
  b[off + 1] = (uint8_t)((v >> 8) & 0xffU);
}

static inline void put_le32(uint8_t *restrict b, size_t off, uint32_t v) {
  b[off] = (uint8_t)(v & 0xffU);
  b[off + 1] = (uint8_t)((v >> 8) & 0xffU);
  b[off + 2] = (uint8_t)((v >> 16) & 0xffU);
  b[off + 3] = (uint8_t)((v >> 24) & 0xffU);
}

static inline uint16_t get_le16(const uint8_t *restrict b, size_t off) {
  return (uint16_t)((uint16_t)b[off] | ((uint16_t)b[off + 1] << 8));
}

static inline uint32_t get_le32(const uint8_t *restrict b, size_t off) {
  return (uint32_t)b[off] | ((uint32_t)b[off + 1] << 8) | ((uint32_t)b[off + 2] << 16) |
         ((uint32_t)b[off + 3] << 24);
}

static void crc32_init(uint32_t *restrict tbl) {
  for (size_t i = 0; i < 256; i++) {
    uint32_t c = (uint32_t)i;
    for (int k = 0; k < 8; k++) c = (c & 1U) ? ((c >> 1) ^ 0xedb88320U) : (c >> 1);
    tbl[i] = c;
  }
}

static inline uint32_t crc32_compute(const uint32_t *restrict tbl, const uint8_t *restrict buf,
                                     size_t off, size_t len) {
  uint32_t crc = 0xffffffffU;
  for (size_t i = 0; i < len; i++) crc = (crc >> 8) ^ tbl[(crc ^ buf[off + i]) & 0xffU];
  return crc ^ 0xffffffffU;
}

typedef struct {
  uint64_t name_hash;
  uint32_t lfh_off;
  uint32_t size;
  uint32_t crc32;
  uint8_t occupied;
} ZipIndexSlot;

typedef struct {
  uint8_t buf[BUF_CAP];
  size_t len;
  uint32_t lfh_offs[N_FILES];
  uint32_t sizes[N_FILES];
  uint32_t crcs[N_FILES];
  ZipIndexSlot index[HT_CAP];
} ZipIndexer;

static size_t zip_build(ZipIndexer *restrict z, const uint32_t *restrict crc_tbl, uint64_t seed) {
  static const char tmpl[] = "assets/shard_000.bin";
  const size_t nlen = sizeof(tmpl) - 1;
  size_t pos = 0;
  uint64_t rng = seed;
  for (size_t f = 0; f < N_FILES; f++) {
    rng = splitmix64(rng);
    size_t fsize = ((size_t)(rng >> 8) & 1023U) + 64;
    z->lfh_offs[f] = (uint32_t)pos;
    z->sizes[f] = (uint32_t)fsize;
    size_t data_pos = pos + 30 + nlen;
    uint8_t b = (uint8_t)(rng & 0xffULL);
    for (size_t i = 0; i < fsize; i++) {
      b = (uint8_t)((uint8_t)(b * 59U) + (uint8_t)(((uint8_t)i) ^ 0xa5U));
      z->buf[data_pos + i] = b;
    }
    uint32_t crc = crc32_compute(crc_tbl, z->buf, data_pos, fsize);
    z->crcs[f] = crc;
    put_le32(z->buf, pos, SIG_LFH);
    put_le16(z->buf, pos + 4, 20);
    put_le16(z->buf, pos + 6, 0);
    put_le16(z->buf, pos + 8, 0);
    put_le16(z->buf, pos + 10, 0);
    put_le16(z->buf, pos + 12, 0);
    put_le32(z->buf, pos + 14, crc);
    put_le32(z->buf, pos + 18, (uint32_t)fsize);
    put_le32(z->buf, pos + 22, (uint32_t)fsize);
    put_le16(z->buf, pos + 26, (uint16_t)nlen);
    put_le16(z->buf, pos + 28, 0);
    memcpy(z->buf + pos + 30, tmpl, nlen);
    z->buf[pos + 30 + 13] = (uint8_t)('0' + ((f / 100) % 10));
    z->buf[pos + 30 + 14] = (uint8_t)('0' + ((f / 10) % 10));
    z->buf[pos + 30 + 15] = (uint8_t)('0' + (f % 10));
    pos = data_pos + fsize;
  }
  size_t cd_start = pos;
  for (size_t f = 0; f < N_FILES; f++) {
    put_le32(z->buf, pos, SIG_CDH);
    put_le16(z->buf, pos + 4, 20);
    put_le16(z->buf, pos + 6, 20);
    put_le16(z->buf, pos + 8, 0);
    put_le16(z->buf, pos + 10, 0);
    put_le16(z->buf, pos + 12, 0);
    put_le16(z->buf, pos + 14, 0);
    put_le32(z->buf, pos + 16, z->crcs[f]);
    put_le32(z->buf, pos + 20, z->sizes[f]);
    put_le32(z->buf, pos + 24, z->sizes[f]);
    put_le16(z->buf, pos + 28, (uint16_t)nlen);
    put_le16(z->buf, pos + 30, 0);
    put_le16(z->buf, pos + 32, 0);
    put_le16(z->buf, pos + 34, 0);
    put_le16(z->buf, pos + 36, 0);
    put_le32(z->buf, pos + 38, 0);
    put_le32(z->buf, pos + 42, z->lfh_offs[f]);
    memcpy(z->buf + pos + 46, tmpl, nlen);
    z->buf[pos + 46 + 13] = (uint8_t)('0' + ((f / 100) % 10));
    z->buf[pos + 46 + 14] = (uint8_t)('0' + ((f / 10) % 10));
    z->buf[pos + 46 + 15] = (uint8_t)('0' + (f % 10));
    pos += 46 + nlen;
  }
  size_t cd_size = pos - cd_start;
  put_le32(z->buf, pos, SIG_EOCD);
  put_le16(z->buf, pos + 4, 0);
  put_le16(z->buf, pos + 6, 0);
  put_le16(z->buf, pos + 8, N_FILES);
  put_le16(z->buf, pos + 10, N_FILES);
  put_le32(z->buf, pos + 12, (uint32_t)cd_size);
  put_le32(z->buf, pos + 16, (uint32_t)cd_start);
  put_le16(z->buf, pos + 20, 12);
  memset(z->buf + pos + 22, 'z', 12);
  z->len = pos + 34;
  return z->len;
}

static uint64_t zip_index_and_verify(ZipIndexer *restrict z, const uint32_t *restrict crc_tbl) {
  for (size_t i = 0; i < HT_CAP; i++) z->index[i].occupied = 0;
  size_t eocd_pos = z->len;
  for (size_t scan = z->len - 22, k = 0; k < 256; k++) {
    if (get_le32(z->buf, scan) == SIG_EOCD) { eocd_pos = scan; break; }
    if (scan == 0) break;
    scan--;
  }
  if (eocd_pos == z->len) return 0xbad0002ULL;
  size_t n_entries = get_le16(z->buf, eocd_pos + 10);
  size_t cd_pos = get_le32(z->buf, eocd_pos + 16);
  for (size_t i = 0; i < n_entries; i++) {
    if (get_le32(z->buf, cd_pos) != SIG_CDH) return 0xbad0003ULL;
    uint32_t crc = get_le32(z->buf, cd_pos + 16);
    uint32_t sz = get_le32(z->buf, cd_pos + 24);
    size_t nlen = get_le16(z->buf, cd_pos + 28);
    size_t elen = get_le16(z->buf, cd_pos + 30);
    size_t clen = get_le16(z->buf, cd_pos + 32);
    uint32_t lfh_off = get_le32(z->buf, cd_pos + 42);
    uint64_t nh = 0xcbf29ce484222325ULL;
    for (size_t k = 0; k < nlen; k++) nh = (nh ^ (uint64_t)z->buf[cd_pos + 46 + k]) * 0x100000001b3ULL;
    size_t slot = (size_t)nh & HT_MASK;
    for (size_t p = 0; p < HT_CAP; p++) {
      if (z->index[slot].occupied == 0) {
        z->index[slot] = (ZipIndexSlot){nh, lfh_off, sz, crc, 1};
        break;
      }
      slot = (slot + 1) & HT_MASK;
    }
    cd_pos += 46 + nlen + elen + clen;
  }
  uint64_t verified = 0, hash = 0x517cc1b727220a95ULL;
  for (size_t s = 0; s < HT_CAP; s++) {
    ZipIndexSlot e = z->index[s];
    if (e.occupied == 1) {
      size_t loff = e.lfh_off;
      if (get_le32(z->buf, loff) != SIG_LFH) return 0xbad0004ULL;
      size_t ln = get_le16(z->buf, loff + 26);
      size_t le = get_le16(z->buf, loff + 28);
      uint32_t got_crc = crc32_compute(crc_tbl, z->buf, loff + 30 + ln + le, e.size);
      if (got_crc == e.crc32) {
        verified++;
        hash = (hash ^ e.name_hash ^ ((uint64_t)got_crc << 16) ^ (uint64_t)e.size) * 0x100000001b3ULL;
      }
    }
  }
  return hash ^ (verified << 40);
}

int main(void) {
  uint32_t crc_tbl[256];
  crc32_init(crc_tbl);
  ZipIndexer *zip = (ZipIndexer *)calloc(1, sizeof(ZipIndexer));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x7870123456789abcULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    (void)zip_build(zip, crc_tbl, 0x78700001ULL + (uint64_t)r * 0x9e3779b9ULL);
    uint64_t h = zip_index_and_verify(zip, crc_tbl);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0397_zip_cdir_indexer checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(zip);
  return 0;
}
