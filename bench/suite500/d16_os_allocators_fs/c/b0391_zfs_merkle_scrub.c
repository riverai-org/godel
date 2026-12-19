#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 D16 (`b0391_zfs_merkle_scrub`): ZFS Merkle block-pointer scrub & mirror self-healing. */

enum {
  N_INDIRECT = 16,
  LEAVES_PER_IND = 16,
  N_LEAVES = 256,
  WORDS_PER_BLK = 128,
  ROUNDS = 50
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

typedef struct {
  uint64_t a, b, c, d;
} Fletcher4;

typedef struct {
  uint32_t dva0;
  uint32_t dva1;
  uint32_t birth_txg;
  Fletcher4 cksum;
} BlkPtr;

static inline bool f4_eq(Fletcher4 x, Fletcher4 y) {
  return x.a == y.a && x.b == y.b && x.c == y.c && x.d == y.d;
}

static Fletcher4 fletcher4_words(const uint32_t *restrict buf, size_t base, size_t n) {
  uint64_t a = 0, b = 0, c = 0, d = 0;
  for (size_t i = 0; i < n; i++) {
    a += (uint64_t)buf[base + i];
    b += a;
    c += b;
    d += c;
  }
  return (Fletcher4){a, b, c, d};
}

static Fletcher4 fletcher4_blkptrs(const BlkPtr *restrict bps, size_t base, size_t n) {
  uint64_t a = 0, b = 0, c = 0, d = 0;
  for (size_t i = 0; i < n; i++) {
    BlkPtr bp = bps[base + i];
    a += (uint64_t)bp.dva0 + bp.cksum.a;
    b += a + bp.cksum.b;
    c += b + bp.cksum.c;
    d += c + bp.cksum.d;
  }
  return (Fletcher4){a, b, c, d};
}

typedef struct {
  uint32_t vdev0[N_LEAVES * WORDS_PER_BLK];
  uint32_t vdev1[N_LEAVES * WORDS_PER_BLK];
  BlkPtr leaf_bps[N_LEAVES];
  BlkPtr ind_bps[N_INDIRECT];
  BlkPtr uberblock;
  uint64_t checked_blks;
  uint64_t healed_vdev0;
  uint64_t healed_vdev1;
  uint64_t uncorrectable;
} ZfsPool;

static void zfs_populate(ZfsPool *restrict p, uint64_t seed) {
  uint64_t rng = seed;
  for (size_t blk = 0; blk < N_LEAVES; blk++) {
    size_t base = blk * WORDS_PER_BLK;
    for (size_t i = 0; i < WORDS_PER_BLK; i++) {
      rng = splitmix64(rng);
      uint32_t w = (uint32_t)rng ^ ((uint32_t)blk << 16);
      p->vdev0[base + i] = w;
      p->vdev1[base + i] = w;
    }
    Fletcher4 ck = fletcher4_words(p->vdev0, base, WORDS_PER_BLK);
    p->leaf_bps[blk] = (BlkPtr){(uint32_t)blk, (uint32_t)blk, 1, ck};
  }
  for (size_t ind = 0; ind < N_INDIRECT; ind++) {
    Fletcher4 ck = fletcher4_blkptrs(p->leaf_bps, ind * LEAVES_PER_IND, LEAVES_PER_IND);
    p->ind_bps[ind] = (BlkPtr){(uint32_t)ind, (uint32_t)ind, 1, ck};
  }
  p->uberblock = (BlkPtr){0, 0, 1, fletcher4_blkptrs(p->ind_bps, 0, N_INDIRECT)};
  p->checked_blks = 0;
  p->healed_vdev0 = 0;
  p->healed_vdev1 = 0;
  p->uncorrectable = 0;
}

static uint64_t zfs_scrub_and_heal(ZfsPool *restrict p) {
  Fletcher4 root_ck = fletcher4_blkptrs(p->ind_bps, 0, N_INDIRECT);
  uint64_t hash = f4_eq(root_ck, p->uberblock.cksum) ? 0x1111ULL : 0xbad0ULL;
  for (size_t ind = 0; ind < N_INDIRECT; ind++) {
    size_t lbase = ind * LEAVES_PER_IND;
    Fletcher4 ind_ck = fletcher4_blkptrs(p->leaf_bps, lbase, LEAVES_PER_IND);
    if (!f4_eq(ind_ck, p->ind_bps[ind].cksum)) {
      p->uncorrectable++;
      continue;
    }
    for (size_t sub = 0; sub < LEAVES_PER_IND; sub++) {
      size_t blk = lbase + sub;
      size_t base = blk * WORDS_PER_BLK;
      Fletcher4 want = p->leaf_bps[blk].cksum;
      Fletcher4 ck0 = fletcher4_words(p->vdev0, base, WORDS_PER_BLK);
      Fletcher4 ck1 = fletcher4_words(p->vdev1, base, WORDS_PER_BLK);
      p->checked_blks++;
      bool ok0 = f4_eq(ck0, want), ok1 = f4_eq(ck1, want);
      if (ok0 && ok1) {
        hash = (hash ^ ck0.d ^ (uint64_t)blk) * 0x100000001b3ULL;
      } else if (!ok0 && ok1) {
        for (size_t i = 0; i < WORDS_PER_BLK; i++) p->vdev0[base + i] = p->vdev1[base + i];
        p->healed_vdev0++;
        hash = (hash ^ ck1.c ^ 0x10000ULL) * 0x100000001b3ULL;
      } else if (ok0 && !ok1) {
        for (size_t i = 0; i < WORDS_PER_BLK; i++) p->vdev1[base + i] = p->vdev0[base + i];
        p->healed_vdev1++;
        hash = (hash ^ ck0.b ^ 0x20000ULL) * 0x100000001b3ULL;
      } else {
        p->uncorrectable++;
      }
    }
  }
  return hash;
}

static uint64_t run_zfs_round(ZfsPool *restrict pool, uint64_t seed) {
  zfs_populate(pool, seed);
  uint64_t rng = seed ^ 0xfeedfaceULL;
  uint64_t hash = 0xcbf29ce484222325ULL;
  for (size_t pass = 0; pass < 6; pass++) {
    for (size_t f = 0; f < 24; f++) {
      rng = splitmix64(rng);
      size_t blk = (size_t)rng & (N_LEAVES - 1);
      size_t woff = (size_t)(rng >> 10) & (WORDS_PER_BLK - 1);
      uint32_t bit = 1U << (uint32_t)((rng >> 20) & 31ULL);
      if (((rng >> 26) & 1ULL) == 0ULL) pool->vdev0[blk * WORDS_PER_BLK + woff] ^= bit;
      else pool->vdev1[blk * WORDS_PER_BLK + woff] ^= bit;
    }
    hash = (hash ^ zfs_scrub_and_heal(pool)) * 0x100000001b3ULL;
  }
  bool eq = true;
  for (size_t i = 0; i < 1024; i++) {
    if (pool->vdev0[i] != pool->vdev1[i]) { eq = false; break; }
  }
  return hash ^ pool->checked_blks ^ (pool->healed_vdev0 << 16) ^ (pool->healed_vdev1 << 32) ^
         (pool->uncorrectable << 48) ^ (eq ? 1ULL : 0ULL);
}

int main(void) {
  ZfsPool *pool = (ZfsPool *)calloc(1, sizeof(ZfsPool));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x7800123456789abcULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    uint64_t h = run_zfs_round(pool, 0x78000001ULL + (uint64_t)r * 0x9e3779b9ULL);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0391_zfs_merkle_scrub checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(pool);
  return 0;
}
