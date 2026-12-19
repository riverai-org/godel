#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 D16 (`b0393_jbd2_redo_recovery`): Linux `jbd2` journaling redo log & 3-pass crash recovery. */

enum {
  J_BLOCKS = 512,
  J_MASK = 511,
  DISK_BLOCKS = 1024,
  BLK_WORDS = 16,
  J_EMPTY = 0,
  J_DESC = 1,
  J_DATA = 2,
  J_COMMIT = 3,
  J_REVOKE = 4,
  ROUNDS = 100
};

static const uint32_t JBD2_MAGIC = 0xc03b3998U;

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
  uint32_t magic;
  uint8_t kind;
  uint32_t seq;
  uint16_t count;
  uint32_t tags[8];
  uint64_t payload[16];
} JbdBlock;

typedef struct {
  JbdBlock journal[J_BLOCKS];
  uint64_t disk[DISK_BLOCKS * BLK_WORDS];
  uint32_t revoke_seq[DISK_BLOCKS];
  size_t j_head;
  size_t j_tail;
  uint32_t next_seq;
  uint64_t replayed_blks;
  uint64_t revoked_skips;
  uint64_t torn_ignored;
} Jbd2Engine;

static void jbd_reset(Jbd2Engine *restrict e, uint64_t seed) {
  for (size_t i = 0; i < J_BLOCKS; i++) e->journal[i] = (JbdBlock){0};
  for (size_t i = 0; i < DISK_BLOCKS * BLK_WORDS; i++) e->disk[i] = seed ^ ((uint64_t)i * 37ULL);
  for (size_t i = 0; i < DISK_BLOCKS; i++) e->revoke_seq[i] = 0;
  e->j_head = 0;
  e->j_tail = 0;
  e->next_seq = 1;
  e->replayed_blks = 0;
  e->revoked_skips = 0;
  e->torn_ignored = 0;
}

static void jbd_append_txn(Jbd2Engine *restrict e, const uint32_t *restrict targets, size_t n_blks,
                           uint64_t seed, bool emit_revoke, bool commit) {
  uint32_t seq = e->next_seq++;
  JbdBlock desc = {0};
  desc.magic = JBD2_MAGIC;
  desc.kind = J_DESC;
  desc.seq = seq;
  desc.count = (uint16_t)n_blks;
  for (size_t i = 0; i < n_blks; i++) desc.tags[i] = targets[i];
  e->journal[e->j_tail++ & J_MASK] = desc;
  uint64_t rng = seed;
  for (size_t i = 0; i < n_blks; i++) {
    JbdBlock db = {0};
    db.magic = JBD2_MAGIC;
    db.kind = J_DATA;
    db.seq = seq;
    db.count = (uint16_t)i;
    for (size_t w = 0; w < BLK_WORDS; w++) {
      rng = splitmix64(rng);
      db.payload[w] = rng ^ ((uint64_t)seq << 32);
    }
    e->journal[e->j_tail++ & J_MASK] = db;
  }
  if (emit_revoke) {
    JbdBlock rv = {0};
    rv.magic = JBD2_MAGIC;
    rv.kind = J_REVOKE;
    rv.seq = seq;
    rv.count = 2;
    rv.tags[0] = (targets[0] + 1U) & (DISK_BLOCKS - 1);
    rv.tags[1] = (targets[0] + 3U) & (DISK_BLOCKS - 1);
    e->journal[e->j_tail++ & J_MASK] = rv;
  }
  if (commit) {
    JbdBlock cb = {0};
    cb.magic = JBD2_MAGIC;
    cb.kind = J_COMMIT;
    cb.seq = seq;
    cb.count = (uint16_t)n_blks;
    e->journal[e->j_tail++ & J_MASK] = cb;
  }
}

static uint32_t jbd_recover(Jbd2Engine *restrict e, size_t start_pos, uint32_t start_seq) {
  for (size_t i = 0; i < DISK_BLOCKS; i++) e->revoke_seq[i] = 0;
  size_t pos = start_pos, scan_end = start_pos;
  uint32_t expect_seq = start_seq, max_commit_seq = start_seq - 1U;
  for (size_t s = 0; s < J_BLOCKS; s++) {
    JbdBlock blk = e->journal[pos & J_MASK];
    if (blk.magic != JBD2_MAGIC || blk.seq != expect_seq) break;
    if (blk.kind == J_DESC) pos += 1 + blk.count;
    else if (blk.kind == J_REVOKE) pos += 1;
    else if (blk.kind == J_COMMIT) {
      max_commit_seq = expect_seq++;
      pos += 1;
      scan_end = pos;
    } else break;
  }
  if (pos > scan_end) e->torn_ignored++;
  for (size_t rpos = start_pos; rpos < scan_end;) {
    JbdBlock blk = e->journal[rpos & J_MASK];
    if (blk.kind == J_DESC) rpos += 1 + blk.count;
    else if (blk.kind == J_REVOKE) {
      if (blk.seq <= max_commit_seq) {
        for (size_t k = 0; k < blk.count; k++) {
          size_t t = blk.tags[k] & (DISK_BLOCKS - 1);
          if (blk.seq > e->revoke_seq[t]) e->revoke_seq[t] = blk.seq;
        }
      }
      rpos += 1;
    } else if (blk.kind == J_COMMIT) rpos += 1;
    else break;
  }
  for (size_t ppos = start_pos; ppos < scan_end;) {
    JbdBlock blk = e->journal[ppos & J_MASK];
    if (blk.kind == J_DESC) {
      size_t cnt = blk.count;
      uint32_t seq = blk.seq;
      for (size_t k = 0; k < cnt; k++) {
        JbdBlock db = e->journal[(ppos + 1 + k) & J_MASK];
        size_t target = blk.tags[k] & (DISK_BLOCKS - 1);
        if (seq <= e->revoke_seq[target]) {
          e->revoked_skips++;
        } else {
          size_t dbase = target * BLK_WORDS;
          for (size_t w = 0; w < BLK_WORDS; w++) e->disk[dbase + w] = db.payload[w];
          e->replayed_blks++;
        }
      }
      ppos += 1 + cnt;
    } else if (blk.kind == J_REVOKE || blk.kind == J_COMMIT) ppos += 1;
    else break;
  }
  return max_commit_seq;
}

static uint64_t run_jbd2_round(Jbd2Engine *restrict eng, uint64_t seed) {
  jbd_reset(eng, seed);
  uint64_t rng = seed;
  uint32_t targets[8];
  uint64_t hash = 0xcbf29ce484222325ULL;
  for (size_t crash = 0; crash < 20; crash++) {
    size_t start_pos = eng->j_tail;
    uint32_t start_seq = eng->next_seq;
    for (size_t t = 0; t < 33; t++) {
      rng = splitmix64(rng);
      size_t n = ((size_t)(rng >> 4) & 3U) + 2;
      for (size_t i = 0; i < n; i++) {
        rng = splitmix64(rng);
        targets[i] = (uint32_t)(rng >> 8) & (DISK_BLOCKS - 1);
      }
      jbd_append_txn(eng, targets, n, rng, (t & 3U) == 2U, t < 32);
    }
    uint32_t last_seq = jbd_recover(eng, start_pos, start_seq);
    hash = (hash ^ ((uint64_t)last_seq + (uint64_t)crash)) * 0x100000001b3ULL;
  }
  uint64_t disk_fold = 0;
  for (size_t i = 0; i < 2048; i++) disk_fold = (disk_fold ^ eng->disk[i]) * 0x100000001b3ULL;
  return hash ^ disk_fold ^ (eng->replayed_blks << 16) ^ (eng->revoked_skips << 32) ^
         (eng->torn_ignored << 48);
}

int main(void) {
  Jbd2Engine *eng = (Jbd2Engine *)calloc(1, sizeof(Jbd2Engine));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x7820123456789abcULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    uint64_t h = run_jbd2_round(eng, 0x78200001ULL + (uint64_t)r * 0x9e3779b9ULL);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0393_jbd2_redo_recovery checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(eng);
  return 0;
}
