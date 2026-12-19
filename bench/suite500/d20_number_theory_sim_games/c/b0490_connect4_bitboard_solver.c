#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 Domain 20 (`b0490_connect4_bitboard_solver`): Connect-4 49-bit
   (7x7 sentinel-padded) bitboard Pascal-Pons negamax alpha-beta solver with
   center-first ordering, immediate-win detection, and upper-bound TT. */

enum { TT_SIZE = 65536, TT_MASK = 65535, NUM_POS = 400 };

static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;
static const uint64_t BOARD_MASK = 0x0000fdfbf7efdfbfULL;
static const uint64_t BOTTOM_MASK = 0x0000040810204081ULL;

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

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }
static inline uint64_t top_mask_col(size_t col) { return 1ULL << (col * 7 + 5); }
static inline uint64_t bot_mask_col(size_t col) { return 1ULL << (col * 7); }
static inline uint64_t col_mask(size_t col) { return 0x3fULL << (col * 7); }

static inline bool is_winning(uint64_t pos) {
  uint64_t m = pos & (pos >> 7);
  if (m & (m >> 14)) return true;
  m = pos & (pos >> 6);
  if (m & (m >> 12)) return true;
  m = pos & (pos >> 8);
  if (m & (m >> 16)) return true;
  m = pos & (pos >> 1);
  return (m & (m >> 2)) != 0ULL;
}

static uint64_t winning_positions(uint64_t pos, uint64_t mask) {
  uint64_t r = (pos << 1) & (pos << 2) & (pos << 3);
  uint64_t p = (pos << 7) & (pos << 14);
  r |= (p & (pos << 21)) | (p & (pos >> 7));
  p = (pos >> 7) & (pos >> 14);
  r |= (p & (pos << 7)) | (p & (pos >> 21));
  p = (pos << 6) & (pos << 12);
  r |= (p & (pos << 18)) | (p & (pos >> 6));
  p = (pos >> 6) & (pos >> 12);
  r |= (p & (pos << 6)) | (p & (pos >> 18));
  p = (pos << 8) & (pos << 16);
  r |= (p & (pos << 24)) | (p & (pos >> 8));
  p = (pos >> 8) & (pos >> 16);
  r |= (p & (pos << 8)) | (p & (pos >> 24));
  return r & (BOARD_MASK ^ mask);
}

typedef struct {
  uint64_t key;
  int8_t val;
} C4Entry;

typedef struct {
  C4Entry tt[TT_SIZE];
  uint64_t nodes;
} C4Solver;

static int negamax(C4Solver *restrict s, uint64_t pos, uint64_t mask, size_t moves, int alpha,
                   int beta, size_t depth) {
  s->nodes++;
  uint64_t possible = (mask + BOTTOM_MASK) & BOARD_MASK;
  uint64_t opp = pos ^ mask;
  uint64_t opp_win = winning_positions(opp, mask);
  uint64_t non_losing = possible & ~(opp_win >> 1);
  uint64_t forced = possible & opp_win;
  if (forced) {
    if (forced & (forced - 1)) return -(42 - (int)moves) / 2;
    non_losing = forced;
  }
  if (!non_losing) return -(42 - (int)moves) / 2;
  if (moves >= 40 || depth == 0) return 0;

  int min_sc = -(40 - (int)moves) / 2;
  if (alpha < min_sc) {
    alpha = min_sc;
    if (alpha >= beta) return alpha;
  }
  int max_sc = (41 - (int)moves) / 2;
  uint64_t key = pos + mask;
  size_t slot = (size_t)((key * 0x9e3779b97f4a7c15ULL) >> 48) & TT_MASK;
  if (s->tt[slot].key == key) {
    int cached = (int)s->tt[slot].val - 22;
    if (cached < max_sc) max_sc = cached;
  }
  if (beta > max_sc) {
    beta = max_sc;
    if (alpha >= beta) return beta;
  }

  static const size_t order[7] = {3, 2, 4, 1, 5, 0, 6};
  for (int oi = 0; oi < 7; oi++) {
    uint64_t mv = non_losing & col_mask(order[oi]);
    if (!mv) continue;
    int sc = -negamax(s, pos ^ mask, mask | mv, moves + 1, -beta, -alpha, depth - 1);
    if (sc >= beta) {
      s->tt[slot] = (C4Entry){key, (int8_t)(sc + 22)};
      return sc;
    }
    if (sc > alpha) alpha = sc;
  }
  s->tt[slot] = (C4Entry){key, (int8_t)(alpha + 22)};
  return alpha;
}

static int solve_c4(C4Solver *restrict s, uint64_t pos, uint64_t mask, size_t moves) {
  if (winning_positions(pos, mask) & ((mask + BOTTOM_MASK) & BOARD_MASK)) {
    return (43 - (int)moves) / 2;
  }
  int lo = -(42 - (int)moves) / 2;
  int hi = (42 - (int)moves) / 2;
  while (lo < hi) {
    int mid = lo + (hi - lo) / 2;
    if (mid <= 0 && lo / 2 < mid) mid = lo / 2;
    else if (mid >= 0 && hi / 2 > mid) mid = hi / 2;
    int r = negamax(s, pos, mask, moves, mid, mid + 1, 22);
    if (r <= mid) hi = r;
    else lo = r;
  }
  return lo;
}

int main(void) {
  uint64_t t0 = clock_ns();
  C4Solver *solver = calloc(1, sizeof(C4Solver));
  uint64_t rng = 0x975c4b17b0a7d001ULL;
  uint64_t checksum = FNV_OFFSET;

  for (size_t p = 0; p < NUM_POS; p++) {
    uint64_t pos = 0, mask = 0;
    size_t moves = 0;
    for (size_t ply = 0; ply < 20; ply++) {
      rng = splitmix64(rng);
      bool played = false;
      for (size_t attempt = 0; attempt < 7; attempt++) {
        size_t col = ((size_t)rng + attempt) % 7;
        if (mask & top_mask_col(col)) continue;
        uint64_t next_mask = mask | (mask + bot_mask_col(col));
        uint64_t next_pos = pos | (next_mask ^ mask);
        if (!is_winning(next_pos)) {
          pos ^= mask;
          mask = next_mask;
          moves++;
          played = true;
          break;
        }
      }
      if (!played) break;
    }
    int sc = solve_c4(solver, pos, mask, moves);
    checksum = fnv_mix(checksum, (uint64_t)(sc + 64));
  }
  checksum = fnv_mix(checksum, solver->nodes);

  free(solver);
  uint64_t t1 = clock_ns();
  printf("RESULT b0490_connect4_bitboard_solver checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
