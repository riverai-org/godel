#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 D16 (`b0392_inode_block_mapper`): Unix/ext2 direct & multi-level indirect inode block mapper. */

enum {
  N_DIRECT = 12,
  PTRS_PER_BLK = 32,
  PTRS_LOG2 = 5,
  PTRS_MASK = 31,
  MAX_META_BLKS = 2048,
  NIL_BLK = 0,
  OPS_PER_ROUND = 16000,
  ROUNDS = 64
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
  uint32_t direct[N_DIRECT];
  uint32_t single_ind;
  uint32_t double_ind;
  uint32_t triple_ind;
  uint64_t blocks_used;
} Inode;

typedef struct {
  Inode inode;
  uint32_t meta[MAX_META_BLKS * PTRS_PER_BLK];
  uint32_t free_meta[MAX_META_BLKS];
  size_t free_top;
  uint32_t next_data_blk;
  uint64_t allocs;
  uint64_t reclaims;
} InodeFs;

static void fs_reset(InodeFs *restrict fs) {
  for (size_t i = 0; i < N_DIRECT; i++) fs->inode.direct[i] = NIL_BLK;
  fs->inode.single_ind = NIL_BLK;
  fs->inode.double_ind = NIL_BLK;
  fs->inode.triple_ind = NIL_BLK;
  fs->inode.blocks_used = 0;
  fs->free_top = MAX_META_BLKS - 1;
  for (size_t i = 0; i < MAX_META_BLKS - 1; i++) fs->free_meta[i] = (uint32_t)(MAX_META_BLKS - 1 - i);
  fs->next_data_blk = 100;
  fs->allocs = 0;
  fs->reclaims = 0;
}

static uint32_t fs_alloc_meta(InodeFs *restrict fs) {
  if (fs->free_top == 0) return NIL_BLK;
  uint32_t id = fs->free_meta[--fs->free_top];
  size_t base = (size_t)id * PTRS_PER_BLK;
  for (size_t i = 0; i < PTRS_PER_BLK; i++) fs->meta[base + i] = NIL_BLK;
  fs->allocs++;
  return id;
}

static inline void fs_free_meta(InodeFs *restrict fs, uint32_t id) {
  if (id != NIL_BLK && fs->free_top < MAX_META_BLKS) {
    fs->free_meta[fs->free_top++] = id;
    fs->reclaims++;
  }
}

static inline uint32_t fs_alloc_data(InodeFs *restrict fs) {
  uint32_t b = fs->next_data_blk++;
  fs->inode.blocks_used++;
  fs->allocs++;
  return b;
}

static inline uint32_t fs_ensure_slot(InodeFs *restrict fs, uint32_t parent, size_t slot) {
  size_t idx = (size_t)parent * PTRS_PER_BLK + slot;
  if (fs->meta[idx] != NIL_BLK) return fs->meta[idx];
  uint32_t nb = fs_alloc_meta(fs);
  fs->meta[idx] = nb;
  return nb;
}

static uint32_t fs_bmap_get(const InodeFs *restrict fs, size_t lblk0) {
  if (lblk0 < N_DIRECT) return fs->inode.direct[lblk0];
  size_t l1 = lblk0 - N_DIRECT;
  if (l1 < PTRS_PER_BLK) {
    uint32_t s = fs->inode.single_ind;
    return (s == NIL_BLK) ? NIL_BLK : fs->meta[(size_t)s * PTRS_PER_BLK + l1];
  }
  size_t l2 = l1 - PTRS_PER_BLK;
  const size_t sq = PTRS_PER_BLK * PTRS_PER_BLK;
  if (l2 < sq) {
    uint32_t d = fs->inode.double_ind;
    if (d == NIL_BLK) return NIL_BLK;
    uint32_t s = fs->meta[(size_t)d * PTRS_PER_BLK + (l2 >> PTRS_LOG2)];
    return (s == NIL_BLK) ? NIL_BLK : fs->meta[(size_t)s * PTRS_PER_BLK + (l2 & PTRS_MASK)];
  }
  size_t l3 = l2 - sq;
  const size_t cu = sq * PTRS_PER_BLK;
  if (l3 < cu) {
    uint32_t t = fs->inode.triple_ind;
    if (t == NIL_BLK) return NIL_BLK;
    uint32_t d = fs->meta[(size_t)t * PTRS_PER_BLK + (l3 >> (PTRS_LOG2 * 2))];
    if (d == NIL_BLK) return NIL_BLK;
    uint32_t s = fs->meta[(size_t)d * PTRS_PER_BLK + ((l3 >> PTRS_LOG2) & PTRS_MASK)];
    return (s == NIL_BLK) ? NIL_BLK : fs->meta[(size_t)s * PTRS_PER_BLK + (l3 & PTRS_MASK)];
  }
  return NIL_BLK;
}

static uint32_t fs_bmap_alloc(InodeFs *restrict fs, size_t lblk0) {
  if (lblk0 < N_DIRECT) {
    if (fs->inode.direct[lblk0] == NIL_BLK) fs->inode.direct[lblk0] = fs_alloc_data(fs);
    return fs->inode.direct[lblk0];
  }
  size_t l1 = lblk0 - N_DIRECT;
  if (l1 < PTRS_PER_BLK) {
    if (fs->inode.single_ind == NIL_BLK) fs->inode.single_ind = fs_alloc_meta(fs);
    uint32_t s = fs->inode.single_ind;
    if (s == NIL_BLK) return NIL_BLK;
    size_t slot = (size_t)s * PTRS_PER_BLK + l1;
    if (fs->meta[slot] == NIL_BLK) fs->meta[slot] = fs_alloc_data(fs);
    return fs->meta[slot];
  }
  size_t l2 = l1 - PTRS_PER_BLK;
  const size_t sq = PTRS_PER_BLK * PTRS_PER_BLK;
  if (l2 < sq) {
    if (fs->inode.double_ind == NIL_BLK) fs->inode.double_ind = fs_alloc_meta(fs);
    uint32_t d = fs->inode.double_ind;
    if (d == NIL_BLK) return NIL_BLK;
    uint32_t s = fs_ensure_slot(fs, d, l2 >> PTRS_LOG2);
    if (s == NIL_BLK) return NIL_BLK;
    size_t slot = (size_t)s * PTRS_PER_BLK + (l2 & PTRS_MASK);
    if (fs->meta[slot] == NIL_BLK) fs->meta[slot] = fs_alloc_data(fs);
    return fs->meta[slot];
  }
  size_t l3 = l2 - sq;
  const size_t cu = sq * PTRS_PER_BLK;
  if (l3 < cu) {
    if (fs->inode.triple_ind == NIL_BLK) fs->inode.triple_ind = fs_alloc_meta(fs);
    uint32_t t = fs->inode.triple_ind;
    if (t == NIL_BLK) return NIL_BLK;
    uint32_t d = fs_ensure_slot(fs, t, l3 >> (PTRS_LOG2 * 2));
    if (d == NIL_BLK) return NIL_BLK;
    uint32_t s = fs_ensure_slot(fs, d, (l3 >> PTRS_LOG2) & PTRS_MASK);
    if (s == NIL_BLK) return NIL_BLK;
    size_t slot = (size_t)s * PTRS_PER_BLK + (l3 & PTRS_MASK);
    if (fs->meta[slot] == NIL_BLK) fs->meta[slot] = fs_alloc_data(fs);
    return fs->meta[slot];
  }
  return NIL_BLK;
}

static void fs_free_indirect(InodeFs *restrict fs, uint32_t blk, size_t depth) {
  if (blk == NIL_BLK) return;
  size_t base = (size_t)blk * PTRS_PER_BLK;
  if (depth == 1) {
    for (size_t i = 0; i < PTRS_PER_BLK; i++) {
      if (fs->meta[base + i] != NIL_BLK) {
        fs->meta[base + i] = NIL_BLK;
        fs->reclaims++;
      }
    }
  } else {
    for (size_t i = 0; i < PTRS_PER_BLK; i++) {
      if (fs->meta[base + i] != NIL_BLK) {
        fs_free_indirect(fs, fs->meta[base + i], depth - 1);
        fs->meta[base + i] = NIL_BLK;
      }
    }
  }
  fs_free_meta(fs, blk);
}

static void fs_truncate_all(InodeFs *restrict fs) {
  for (size_t i = 0; i < N_DIRECT; i++) {
    if (fs->inode.direct[i] != NIL_BLK) {
      fs->inode.direct[i] = NIL_BLK;
      fs->reclaims++;
    }
  }
  fs_free_indirect(fs, fs->inode.single_ind, 1);
  fs_free_indirect(fs, fs->inode.double_ind, 2);
  fs_free_indirect(fs, fs->inode.triple_ind, 3);
  fs->inode.single_ind = NIL_BLK;
  fs->inode.double_ind = NIL_BLK;
  fs->inode.triple_ind = NIL_BLK;
  fs->inode.blocks_used = 0;
}

static uint64_t run_inode_round(InodeFs *restrict fs, uint64_t seed) {
  fs_reset(fs);
  uint64_t rng = seed;
  uint64_t hash = 0xcbf29ce484222325ULL;
  for (size_t step = 0; step < OPS_PER_ROUND; step++) {
    rng = splitmix64(rng);
    uint64_t tier = rng & 7ULL;
    size_t lblk = (tier < 2ULL) ? ((size_t)(rng >> 8) % 44)
                : (tier < 5ULL) ? ((size_t)(rng >> 8) % 1068)
                                : ((size_t)(rng >> 8) % 30000);
    if (((rng >> 24) & 3ULL) == 0ULL) {
      uint32_t b = fs_bmap_alloc(fs, lblk);
      hash = (hash ^ ((uint64_t)b + (uint64_t)lblk)) * 0x100000001b3ULL;
    } else {
      uint32_t b = fs_bmap_get(fs, lblk);
      hash = (hash ^ ((uint64_t)b + (uint64_t)step)) * 0x100000001b3ULL;
    }
    if ((step & 4095U) == 4095U) fs_truncate_all(fs);
  }
  uint64_t dir_live = 0;
  for (size_t i = 0; i < N_DIRECT; i++) {
    if (fs->inode.direct[i] != NIL_BLK) dir_live++;
  }
  fs_truncate_all(fs);
  return hash ^ fs->allocs ^ (fs->reclaims << 18) ^ (uint64_t)fs->free_top ^ (dir_live << 40);
}

int main(void) {
  InodeFs *fs = (InodeFs *)calloc(1, sizeof(InodeFs));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x7810123456789abcULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    uint64_t h = run_inode_round(fs, 0x78100001ULL + (uint64_t)r * 0x9e3779b9ULL);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0392_inode_block_mapper checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(fs);
  return 0;
}
