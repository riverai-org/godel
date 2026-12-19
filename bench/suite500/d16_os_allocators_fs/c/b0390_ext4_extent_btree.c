#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 D16 (`b0390_ext4_extent_btree`): ext4 extent B-tree allocator & logical-to-physical mapper. */

enum {
  LEAF_CAP = 16,
  MAX_LEAVES = 256,
  MAX_INDEX = 256,
  ROUNDS = 96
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
  uint32_t lblk;
  uint16_t len;
  uint32_t pblk;
} Extent;

typedef struct {
  uint32_t first_lblk;
  uint32_t leaf_id;
} IndexEntry;

typedef struct {
  Extent leaves[MAX_LEAVES * LEAF_CAP];
  size_t leaf_len[MAX_LEAVES];
  IndexEntry index[MAX_INDEX];
  size_t index_len;
  size_t num_leaves;
  uint32_t next_pblk;
  uint64_t merges;
  uint64_t splits;
  uint64_t punches;
} Ext4ExtentTree;

static void ext4_reset(Ext4ExtentTree *restrict t) {
  t->leaf_len[0] = 0;
  t->index[0] = (IndexEntry){0, 0};
  t->index_len = 1;
  t->num_leaves = 1;
  t->next_pblk = 1024;
  t->merges = 0;
  t->splits = 0;
  t->punches = 0;
}

static inline size_t ext4_find_leaf(const Ext4ExtentTree *restrict t, uint32_t lblk) {
  size_t lo = 0, hi = t->index_len;
  while (lo + 1 < hi) {
    size_t mid = lo + ((hi - lo) >> 1);
    if (t->index[mid].first_lblk <= lblk) lo = mid;
    else hi = mid;
  }
  return lo;
}

static uint32_t ext4_lookup(const Ext4ExtentTree *restrict t, uint32_t lblk) {
  size_t idx_pos = ext4_find_leaf(t, lblk);
  size_t lid = t->index[idx_pos].leaf_id;
  size_t base = lid * LEAF_CAP;
  size_t lo = 0, hi = t->leaf_len[lid];
  while (lo < hi) {
    size_t mid = lo + ((hi - lo) >> 1);
    Extent ex = t->leaves[base + mid];
    if (lblk < ex.lblk) hi = mid;
    else if (lblk >= ex.lblk + (uint32_t)ex.len) lo = mid + 1;
    else return ex.pblk + (lblk - ex.lblk);
  }
  return 0;
}

static bool ext4_split_leaf(Ext4ExtentTree *restrict t, size_t idx_pos) {
  if (t->num_leaves >= MAX_LEAVES || t->index_len >= MAX_INDEX) return false;
  size_t old_id = t->index[idx_pos].leaf_id;
  size_t new_id = t->num_leaves++;
  size_t n = t->leaf_len[old_id];
  size_t half = n >> 1;
  size_t ob = old_id * LEAF_CAP, nb = new_id * LEAF_CAP;
  for (size_t i = 0; i < n - half; i++) t->leaves[nb + i] = t->leaves[ob + half + i];
  t->leaf_len[old_id] = half;
  t->leaf_len[new_id] = n - half;
  for (size_t k = t->index_len; k > idx_pos + 1; k--) t->index[k] = t->index[k - 1];
  t->index[idx_pos + 1] = (IndexEntry){t->leaves[nb].lblk, (uint32_t)new_id};
  t->index_len++;
  t->splits++;
  return true;
}

static void ext4_insert(Ext4ExtentTree *restrict t, uint32_t lblk, uint16_t len, uint32_t pblk) {
  size_t idx_pos = ext4_find_leaf(t, lblk);
  size_t lid = t->index[idx_pos].leaf_id;
  if (t->leaf_len[lid] >= LEAF_CAP) {
    if (!ext4_split_leaf(t, idx_pos)) return;
    idx_pos = ext4_find_leaf(t, lblk);
    lid = t->index[idx_pos].leaf_id;
  }
  size_t base = lid * LEAF_CAP;
  size_t n = t->leaf_len[lid];
  size_t pos = 0;
  while (pos < n && t->leaves[base + pos].lblk < lblk) pos++;
  if (pos > 0) {
    Extent prev = t->leaves[base + pos - 1];
    if (prev.lblk + (uint32_t)prev.len > lblk) return;
    if (prev.lblk + (uint32_t)prev.len == lblk && prev.pblk + (uint32_t)prev.len == pblk &&
        (uint32_t)prev.len + (uint32_t)len <= 32768U) {
      t->leaves[base + pos - 1].len = (uint16_t)(prev.len + len);
      t->merges++;
      return;
    }
  }
  if (pos < n && lblk + (uint32_t)len > t->leaves[base + pos].lblk) return;
  for (size_t k = n; k > pos; k--) t->leaves[base + k] = t->leaves[base + k - 1];
  t->leaves[base + pos] = (Extent){lblk, len, pblk};
  t->leaf_len[lid] = n + 1;
  if (pos == 0 && idx_pos > 0) t->index[idx_pos].first_lblk = lblk;
}

static void ext4_punch(Ext4ExtentTree *restrict t, uint32_t lblk) {
  size_t idx_pos = ext4_find_leaf(t, lblk);
  size_t lid = t->index[idx_pos].leaf_id;
  size_t base = lid * LEAF_CAP;
  size_t n = t->leaf_len[lid];
  for (size_t i = 0; i < n; i++) {
    Extent ex = t->leaves[base + i];
    if (lblk >= ex.lblk && lblk < ex.lblk + (uint32_t)ex.len) {
      if (ex.len <= 1U) {
        for (size_t k = i; k + 1 < n; k++) t->leaves[base + k] = t->leaves[base + k + 1];
        t->leaf_len[lid] = n - 1;
      } else if (lblk == ex.lblk) {
        t->leaves[base + i] = (Extent){ex.lblk + 1U, (uint16_t)(ex.len - 1U), ex.pblk + 1U};
      } else {
        t->leaves[base + i].len = (uint16_t)(lblk - ex.lblk);
      }
      t->punches++;
      return;
    }
  }
}

static uint64_t run_ext4_round(Ext4ExtentTree *restrict tree, uint64_t seed) {
  ext4_reset(tree);
  uint64_t rng = seed;
  uint64_t hash = 0xcbf29ce484222325ULL;
  uint32_t seq_lblk = 0;
  for (size_t step = 0; step < 4000; step++) {
    rng = splitmix64(rng);
    uint64_t op = rng & 7ULL;
    if (op < 3ULL) {
      uint16_t len = (uint16_t)(((uint16_t)(rng >> 8) & 15U) + 1U);
      uint32_t pblk = tree->next_pblk;
      tree->next_pblk = pblk + (uint32_t)len;
      ext4_insert(tree, seq_lblk, len, pblk);
      seq_lblk += (uint32_t)len;
    } else if (op == 3ULL) {
      uint32_t lb = (uint32_t)(rng >> 8) & 0x3fffU;
      uint16_t len = (uint16_t)(((uint16_t)(rng >> 22) & 7U) + 1U);
      uint32_t pblk = tree->next_pblk + 7U;
      tree->next_pblk = pblk + (uint32_t)len;
      ext4_insert(tree, lb, len, pblk);
    } else if (op == 4ULL) {
      ext4_punch(tree, (uint32_t)(rng >> 8) & 0x3fffU);
    } else {
      uint32_t p = ext4_lookup(tree, (uint32_t)(rng >> 8) & 0x3fffU);
      hash = (hash ^ ((uint64_t)p + (uint64_t)step)) * 0x100000001b3ULL;
    }
  }
  uint64_t total_ext = 0;
  for (size_t i = 0; i < tree->num_leaves; i++) total_ext += (uint64_t)tree->leaf_len[i];
  return hash ^ tree->merges ^ (tree->splits << 16) ^ (tree->punches << 32) ^ (total_ext << 44);
}

int main(void) {
  Ext4ExtentTree *tree = (Ext4ExtentTree *)calloc(1, sizeof(Ext4ExtentTree));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x7780123456789abcULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    uint64_t h = run_ext4_round(tree, 0x77800001ULL + (uint64_t)r * 0x9e3779b9ULL);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0390_ext4_extent_btree checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(tree);
  return 0;
}
