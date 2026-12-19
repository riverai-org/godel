#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 D16 (`b0399_unified_diff_patch`): Unified `diff -u` fuzzy hunk patch applier. */

enum {
  N_LINES = 2048,
  MAX_OUT = 4096,
  N_HUNKS = 64,
  MAX_HUNK_OPS = 16,
  MAX_SEARCH = 48,
  OP_CTX = 0,
  OP_DEL = 1,
  OP_INS = 2,
  ROUNDS = 1000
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
  uint8_t kind;
  uint64_t line_hash;
} HunkOp;

typedef struct {
  size_t hint_line;
  size_t n_ops;
  size_t old_len;
  HunkOp ops[MAX_HUNK_OPS];
} DiffHunk;

typedef struct {
  uint64_t orig[N_LINES];
  uint64_t out[MAX_OUT];
  size_t out_len;
  DiffHunk hunks[N_HUNKS];
  uint64_t applied_exact;
  uint64_t applied_fuzzy;
  uint64_t rejected;
  uint64_t total_drift;
} FuzzyPatcher;

static void patch_build(FuzzyPatcher *restrict p, uint64_t seed) {
  uint64_t rng = seed;
  for (size_t i = 0; i < N_LINES; i++) {
    rng = splitmix64(rng);
    p->orig[i] = rng;
  }
  for (size_t h = 0; h < N_HUNKS; h++) {
    rng = splitmix64(rng);
    size_t true_start = h * 30 + 4;
    size_t drift_raw = (size_t)(rng >> 8) % 21;
    size_t hint = (true_start + 10 >= drift_raw) ? (true_start + 10 - drift_raw) : 0;
    DiffHunk *hk = &p->hunks[h];
    hk->hint_line = hint;
    hk->old_len = 8;
    size_t k = 0;
    for (size_t c = 0; c < 3; c++) {
      uint64_t lh = p->orig[true_start + c];
      if (c == 0 && (h & 7U) == 3U) lh ^= 1ULL;
      hk->ops[k++] = (HunkOp){OP_CTX, lh};
    }
    hk->ops[k++] = (HunkOp){OP_DEL, p->orig[true_start + 3]};
    hk->ops[k++] = (HunkOp){OP_DEL, p->orig[true_start + 4]};
    for (size_t ins = 0; ins < 3; ins++) {
      rng = splitmix64(rng);
      hk->ops[k++] = (HunkOp){OP_INS, rng ^ (uint64_t)ins};
    }
    for (size_t c = 0; c < 3; c++) {
      uint64_t lh = p->orig[true_start + 5 + c];
      if (c == 2 && (h & 7U) == 3U) lh ^= 2ULL;
      if (c == 0 && (h & 15U) == 15U) lh ^= 0xffULL;
      hk->ops[k++] = (HunkOp){OP_CTX, lh};
    }
    hk->n_ops = k;
  }
  p->applied_exact = 0;
  p->applied_fuzzy = 0;
  p->rejected = 0;
  p->total_drift = 0;
}

static bool patch_matches_at(const FuzzyPatcher *restrict p, const DiffHunk *restrict h,
                             size_t pos, size_t fuzz) {
  if (pos + h->old_len > N_LINES) return false;
  size_t old_idx = 0;
  for (size_t i = 0; i < h->n_ops; i++) {
    HunkOp op = h->ops[i];
    if (op.kind == OP_CTX) {
      bool skip = (old_idx < fuzz || old_idx + fuzz >= h->old_len);
      if (!skip && p->orig[pos + old_idx] != op.line_hash) return false;
      old_idx++;
    } else if (op.kind == OP_DEL) {
      if (p->orig[pos + old_idx] != op.line_hash) return false;
      old_idx++;
    }
  }
  return true;
}

static void patch_locate(const FuzzyPatcher *restrict p, const DiffHunk *restrict h, size_t min_pos,
                         size_t *restrict pos_out, size_t *restrict fuzz_out) {
  for (size_t fuzz = 0; fuzz <= 2; fuzz++) {
    for (size_t delta = 0; delta < MAX_SEARCH; delta++) {
      if (h->hint_line + delta >= min_pos && patch_matches_at(p, h, h->hint_line + delta, fuzz)) {
        *pos_out = h->hint_line + delta;
        *fuzz_out = fuzz;
        return;
      }
      if (delta > 0 && h->hint_line >= delta && h->hint_line - delta >= min_pos) {
        size_t cand = h->hint_line - delta;
        if (patch_matches_at(p, h, cand, fuzz)) {
          *pos_out = cand;
          *fuzz_out = fuzz;
          return;
        }
      }
    }
  }
  *pos_out = N_LINES;
  *fuzz_out = 99;
}

static uint64_t patch_apply_all(FuzzyPatcher *restrict p) {
  size_t src_pos = 0, out_pos = 0;
  for (size_t i = 0; i < N_HUNKS; i++) {
    const DiffHunk *h = &p->hunks[i];
    size_t found_pos = N_LINES, fuzz = 99;
    patch_locate(p, h, src_pos, &found_pos, &fuzz);
    if (found_pos >= N_LINES) { p->rejected++; continue; }
    for (size_t q = src_pos; q < found_pos; q++) p->out[out_pos++] = p->orig[q];
    size_t drift = (found_pos >= h->hint_line) ? (found_pos - h->hint_line) : (h->hint_line - found_pos);
    p->total_drift += (uint64_t)drift;
    if (fuzz == 0) p->applied_exact++;
    else p->applied_fuzzy++;
    size_t cur_old = found_pos;
    for (size_t k = 0; k < h->n_ops; k++) {
      HunkOp op = h->ops[k];
      if (op.kind == OP_CTX) p->out[out_pos++] = p->orig[cur_old++];
      else if (op.kind == OP_DEL) cur_old++;
      else p->out[out_pos++] = op.line_hash;
    }
    src_pos = cur_old;
  }
  for (size_t q = src_pos; q < N_LINES; q++) p->out[out_pos++] = p->orig[q];
  p->out_len = out_pos;
  uint64_t doc_h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < out_pos; i++) doc_h = (doc_h ^ p->out[i]) * 0x100000001b3ULL;
  return doc_h ^ (p->applied_exact << 12) ^ (p->applied_fuzzy << 24) ^ (p->rejected << 36) ^
         (p->total_drift << 44) ^ (uint64_t)out_pos;
}

int main(void) {
  FuzzyPatcher *patcher = (FuzzyPatcher *)calloc(1, sizeof(FuzzyPatcher));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x7940123456789abcULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    patch_build(patcher, 0x79400001ULL + (uint64_t)r * 0x9e3779b9ULL);
    uint64_t h = patch_apply_all(patcher);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0399_unified_diff_patch checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(patcher);
  return 0;
}
