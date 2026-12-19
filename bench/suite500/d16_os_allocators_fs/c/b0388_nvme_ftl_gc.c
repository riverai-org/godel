#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 D16 (`b0388_nvme_ftl_gc`): NVMe Flash Translation Layer with wear-leveling GC. */

enum {
  NUM_BLOCKS = 64,
  PAGES_PER_BLK = 64,
  TOTAL_PPAS = 4096,
  NUM_LBAS = 3072,
  PAGE_FREE = 0,
  PAGE_VALID = 1,
  PAGE_INVALID = 2,
  OPS_PER_ROUND = 24000,
  ROUNDS = 56
};

static const uint32_t UNMAPPED = 0xffffffffU;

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
  uint16_t write_ptr;
  uint16_t valid_cnt;
  uint16_t invalid_cnt;
  uint32_t erase_cnt;
  uint8_t is_free;
} FlashBlock;

typedef struct {
  uint32_t l2p[NUM_LBAS];
  uint32_t p2l[TOTAL_PPAS];
  uint8_t page_state[TOTAL_PPAS];
  uint64_t page_data[TOTAL_PPAS];
  FlashBlock blocks[NUM_BLOCKS];
  size_t active_blk;
  size_t gc_blk;
  size_t free_blocks;
  uint64_t gc_runs;
  uint64_t pages_migrated;
  uint64_t total_erases;
  uint64_t host_writes;
} NvmeFtl;

static void ftl_reset(NvmeFtl *restrict f) {
  for (size_t i = 0; i < NUM_LBAS; i++) f->l2p[i] = UNMAPPED;
  for (size_t i = 0; i < TOTAL_PPAS; i++) {
    f->p2l[i] = UNMAPPED;
    f->page_state[i] = PAGE_FREE;
    f->page_data[i] = 0;
  }
  for (size_t b = 0; b < NUM_BLOCKS; b++) f->blocks[b] = (FlashBlock){0, 0, 0, 0, 1};
  f->blocks[0].is_free = 0;
  f->blocks[1].is_free = 0;
  f->active_blk = 0;
  f->gc_blk = 1;
  f->free_blocks = NUM_BLOCKS - 2;
  f->gc_runs = 0;
  f->pages_migrated = 0;
  f->total_erases = 0;
  f->host_writes = 0;
}

static size_t ftl_pick_free(const NvmeFtl *restrict f) {
  size_t best = NUM_BLOCKS;
  uint32_t best_ec = 0xffffffffU;
  for (size_t b = 0; b < NUM_BLOCKS; b++) {
    if (f->blocks[b].is_free == 1 && f->blocks[b].erase_cnt < best_ec) {
      best_ec = f->blocks[b].erase_cnt;
      best = b;
    }
  }
  return best;
}

static inline void ftl_invalidate(NvmeFtl *restrict f, size_t lba) {
  uint32_t old = f->l2p[lba];
  if (old != UNMAPPED) {
    f->page_state[old] = PAGE_INVALID;
    f->p2l[old] = UNMAPPED;
    size_t blk = (size_t)old >> 6;
    f->blocks[blk].valid_cnt--;
    f->blocks[blk].invalid_cnt++;
    f->l2p[lba] = UNMAPPED;
  }
}

static inline void ftl_program(NvmeFtl *restrict f, size_t blk, size_t lba, uint64_t data) {
  size_t off = f->blocks[blk].write_ptr++;
  size_t ppa = blk * PAGES_PER_BLK + off;
  f->blocks[blk].valid_cnt++;
  f->page_state[ppa] = PAGE_VALID;
  f->page_data[ppa] = data;
  f->p2l[ppa] = (uint32_t)lba;
  f->l2p[lba] = (uint32_t)ppa;
}

static void ftl_gc_once(NvmeFtl *restrict f) {
  size_t victim = NUM_BLOCKS;
  int64_t best_score = -1000000000LL;
  for (size_t b = 0; b < NUM_BLOCKS; b++) {
    FlashBlock blk = f->blocks[b];
    if (b != f->active_blk && b != f->gc_blk && blk.is_free == 0 && blk.write_ptr == PAGES_PER_BLK) {
      int64_t score = (int64_t)blk.invalid_cnt * 4LL - (int64_t)blk.erase_cnt;
      if (score > best_score) {
        best_score = score;
        victim = b;
      }
    }
  }
  if (victim == NUM_BLOCKS) return;
  f->gc_runs++;
  size_t base = victim * PAGES_PER_BLK;
  for (size_t p = 0; p < PAGES_PER_BLK; p++) {
    size_t ppa = base + p;
    if (f->page_state[ppa] == PAGE_VALID) {
      size_t lba = f->p2l[ppa];
      uint64_t data = f->page_data[ppa];
      if (f->blocks[f->gc_blk].write_ptr >= PAGES_PER_BLK) {
        size_t nb = ftl_pick_free(f);
        if (nb < NUM_BLOCKS) {
          f->blocks[nb].is_free = 0;
          f->free_blocks--;
          f->gc_blk = nb;
        } else {
          break;
        }
      }
      ftl_program(f, f->gc_blk, lba, data);
      f->pages_migrated++;
    }
    f->page_state[ppa] = PAGE_FREE;
    f->p2l[ppa] = UNMAPPED;
  }
  f->blocks[victim].write_ptr = 0;
  f->blocks[victim].valid_cnt = 0;
  f->blocks[victim].invalid_cnt = 0;
  f->blocks[victim].erase_cnt++;
  f->blocks[victim].is_free = 1;
  f->free_blocks++;
  f->total_erases++;
}

static void ftl_write(NvmeFtl *restrict f, size_t lba, uint64_t data) {
  ftl_invalidate(f, lba);
  if (f->blocks[f->active_blk].write_ptr >= PAGES_PER_BLK) {
    if (f->free_blocks <= 3) ftl_gc_once(f);
    size_t nb = ftl_pick_free(f);
    if (nb < NUM_BLOCKS) {
      f->blocks[nb].is_free = 0;
      f->free_blocks--;
      f->active_blk = nb;
    } else {
      return;
    }
  }
  ftl_program(f, f->active_blk, lba, data);
  f->host_writes++;
}

static uint64_t run_ftl_round(NvmeFtl *restrict ftl, uint64_t seed) {
  ftl_reset(ftl);
  uint64_t rng = seed;
  uint64_t hash = 0xcbf29ce484222325ULL;
  for (size_t step = 0; step < OPS_PER_ROUND; step++) {
    rng = splitmix64(rng);
    size_t lba = (((rng >> 4) & 3ULL) != 0ULL) ? ((size_t)(rng >> 8) & 511U)
                                               : ((size_t)(rng >> 8) % NUM_LBAS);
    uint64_t op = rng & 7ULL;
    if (op < 5ULL) ftl_write(ftl, lba, rng ^ (uint64_t)step);
    else if (op == 5ULL) ftl_invalidate(ftl, lba);
    else {
      uint32_t ppa = ftl->l2p[lba];
      uint64_t d = (ppa == UNMAPPED) ? 0ULL : ftl->page_data[ppa];
      hash = (hash ^ d ^ (uint64_t)lba) * 0x100000001b3ULL;
    }
  }
  uint64_t max_ec = 0, sum_valid = 0;
  for (size_t b = 0; b < NUM_BLOCKS; b++) {
    if (ftl->blocks[b].erase_cnt > max_ec) max_ec = ftl->blocks[b].erase_cnt;
    sum_valid += ftl->blocks[b].valid_cnt;
  }
  return hash ^ ftl->gc_runs ^ (ftl->pages_migrated << 14) ^ (ftl->total_erases << 32) ^
         (max_ec << 48) ^ sum_valid;
}

int main(void) {
  NvmeFtl *ftl = (NvmeFtl *)calloc(1, sizeof(NvmeFtl));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x775123456789abcdULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    uint64_t h = run_ftl_round(ftl, 0x77500001ULL + (uint64_t)r * 0x9e3779b9ULL);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0388_nvme_ftl_gc checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(ftl);
  return 0;
}
