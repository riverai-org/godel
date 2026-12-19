#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { K_DATA = 16, M_PARITY = 4, N_TOTAL = 20, SHARD_BYTES = 512, N_BLOCKS = 192 };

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

typedef struct {
  uint8_t gf_exp[512];
  uint8_t gf_log[256];
  uint8_t mul_tbl[65536];
  uint8_t gen[N_TOTAL * K_DATA];
  uint8_t mat[K_DATA * K_DATA];
  uint8_t inv[K_DATA * K_DATA];
  uint8_t shards[N_TOTAL * SHARD_BYTES];
  uint8_t recovered[K_DATA * SHARD_BYTES];
  uint64_t verified_bytes;
} RsCodec;

static void rs_init(RsCodec *restrict rs) {
  uint32_t x = 1;
  for (size_t i = 0; i < 255; i++) {
    rs->gf_exp[i] = (uint8_t)x;
    rs->gf_log[x] = (uint8_t)i;
    x <<= 1;
    if (x & 0x100U) x ^= 0x11dU;
  }
  for (size_t i = 255; i < 512; i++) rs->gf_exp[i] = rs->gf_exp[i - 255];
  for (size_t a = 1; a < 256; a++) {
    size_t la = rs->gf_log[a];
    uint8_t *restrict row = rs->mul_tbl + (a << 8);
    for (size_t b = 1; b < 256; b++) row[b] = rs->gf_exp[la + rs->gf_log[b]];
  }
  for (size_t r = 0; r < K_DATA; r++) rs->gen[r * K_DATA + r] = 1;
  for (size_t p = 0; p < M_PARITY; p++) {
    uint8_t xi = (uint8_t)(K_DATA + p);
    for (size_t c = 0; c < K_DATA; c++) {
      uint8_t denom = xi ^ (uint8_t)c;
      rs->gen[(K_DATA + p) * K_DATA + c] = rs->gf_exp[255 - rs->gf_log[denom]];
    }
  }
}

static void encode_parity(RsCodec *restrict rs) {
  for (size_t p = 0; p < M_PARITY; p++) {
    uint8_t *restrict dst = rs->shards + (K_DATA + p) * SHARD_BYTES;
    memset(dst, 0, SHARD_BYTES);
    const uint8_t *restrict grow = rs->gen + (K_DATA + p) * K_DATA;
    for (size_t c = 0; c < K_DATA; c++) {
      const uint8_t *restrict mt = rs->mul_tbl + ((size_t)grow[c] << 8);
      const uint8_t *restrict src = rs->shards + c * SHARD_BYTES;
      for (size_t b = 0; b < SHARD_BYTES; b++) dst[b] ^= mt[src[b]];
    }
  }
}

static void invert_submatrix(RsCodec *restrict rs, const size_t *restrict surviving) {
  for (size_t r = 0; r < K_DATA; r++) {
    memcpy(rs->mat + r * K_DATA, rs->gen + surviving[r] * K_DATA, K_DATA);
    memset(rs->inv + r * K_DATA, 0, K_DATA);
    rs->inv[r * K_DATA + r] = 1;
  }
  for (size_t col = 0; col < K_DATA; col++) {
    size_t piv = col;
    for (size_t r = col; r < K_DATA; r++) {
      if (rs->mat[r * K_DATA + col] != 0) { piv = r; break; }
    }
    if (piv != col) {
      for (size_t c = 0; c < K_DATA; c++) {
        uint8_t tm = rs->mat[col * K_DATA + c];
        rs->mat[col * K_DATA + c] = rs->mat[piv * K_DATA + c];
        rs->mat[piv * K_DATA + c] = tm;
        uint8_t ti = rs->inv[col * K_DATA + c];
        rs->inv[col * K_DATA + c] = rs->inv[piv * K_DATA + c];
        rs->inv[piv * K_DATA + c] = ti;
      }
    }
    uint8_t pv = rs->mat[col * K_DATA + col];
    uint8_t scale = (pv == 0) ? 0 : rs->gf_exp[255 - rs->gf_log[pv]];
    const uint8_t *restrict smt = rs->mul_tbl + ((size_t)scale << 8);
    for (size_t c = 0; c < K_DATA; c++) {
      rs->mat[col * K_DATA + c] = smt[rs->mat[col * K_DATA + c]];
      rs->inv[col * K_DATA + c] = smt[rs->inv[col * K_DATA + c]];
    }
    for (size_t r = 0; r < K_DATA; r++) {
      if (r != col && rs->mat[r * K_DATA + col] != 0) {
        const uint8_t *restrict fmt = rs->mul_tbl + ((size_t)rs->mat[r * K_DATA + col] << 8);
        for (size_t c = 0; c < K_DATA; c++) {
          rs->mat[r * K_DATA + c] ^= fmt[rs->mat[col * K_DATA + c]];
          rs->inv[r * K_DATA + c] ^= fmt[rs->inv[col * K_DATA + c]];
        }
      }
    }
  }
}

static uint64_t recover_burst(RsCodec *restrict rs, size_t erased_start,
                              const size_t *restrict surviving) {
  invert_submatrix(rs, surviving);
  uint64_t acc = 0;
  for (size_t r = erased_start; r < erased_start + M_PARITY; r++) {
    uint8_t *restrict dst = rs->recovered + r * SHARD_BYTES;
    memset(dst, 0, SHARD_BYTES);
    const uint8_t *restrict irow = rs->inv + r * K_DATA;
    for (size_t c = 0; c < K_DATA; c++) {
      if (irow[c] != 0) {
        const uint8_t *restrict mt = rs->mul_tbl + ((size_t)irow[c] << 8);
        const uint8_t *restrict src = rs->shards + surviving[c] * SHARD_BYTES;
        for (size_t b = 0; b < SHARD_BYTES; b++) dst[b] ^= mt[src[b]];
      }
    }
    const uint8_t *restrict orig = rs->shards + r * SHARD_BYTES;
    uint64_t ok_b = 0;
    for (size_t b = 0; b < SHARD_BYTES; b++) {
      if (dst[b] == orig[b]) ok_b++;
      acc = (acc * 31ULL) ^ (uint64_t)dst[b];
    }
    rs->verified_bytes += ok_b;
  }
  return acc;
}

int main(void) {
  RsCodec *rs = (RsCodec *)calloc(1, sizeof(RsCodec));
  rs_init(rs);
  size_t surviving[K_DATA];
  uint64_t rng = 0x73800738fecc0738ULL;
  for (size_t i = 0; i < K_DATA * SHARD_BYTES; i++) {
    rng = splitmix64(rng);
    rs->shards[i] = (uint8_t)(rng & 0xffULL);
  }

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t blk = 0; blk < N_BLOCKS; blk++) {
    uint8_t delta = (uint8_t)((blk * 37 + 13) & 0xff);
    size_t pos = blk & (SHARD_BYTES - 1);
    for (size_t s = 0; s < K_DATA; s++) rs->shards[s * SHARD_BYTES + pos] ^= delta;
    encode_parity(rs);
    size_t erased_start = blk % (K_DATA - M_PARITY + 1);
    size_t si = 0;
    for (size_t idx = 0; idx < N_TOTAL; idx++) {
      if (idx < erased_start || idx >= erased_start + M_PARITY) surviving[si++] = idx;
    }
    uint64_t rec_h = recover_burst(rs, erased_start, surviving);
    checksum = (checksum ^ rec_h ^ (uint64_t)blk) * 0x100000001b3ULL;
  }
  checksum = (checksum ^ rs->verified_bytes) * 0x100000001b3ULL;
  uint64_t t1 = clock_ns();

  printf("RESULT b0369_rs_fec_udp_recovery checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(rs);
  return 0;
}
