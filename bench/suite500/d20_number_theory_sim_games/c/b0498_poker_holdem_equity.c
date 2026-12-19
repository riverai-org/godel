#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <time.h>

/* Suite500 Domain 20 (`b0498_poker_holdem_equity`): Texas Hold'em 7-card
   bitmask/LUT hand-rank evaluator running 6-player Monte Carlo equity
   rollouts across 45,000 deals. */

enum { LUT_SZ = 8192, N_PLAYERS = 6, DEALS = 45000 };

static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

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

static uint8_t straight_hi[LUT_SZ];
static uint32_t top5_score[LUT_SZ];

static void build_luts(void) {
  for (size_t m = 0; m < LUT_SZ; m++) {
    uint32_t mu = (uint32_t)m;
    uint8_t sh = 0;
    for (int hi = 12; hi >= 4; hi--) {
      uint32_t pat = 0x1fU << (hi - 4);
      if ((mu & pat) == pat) { sh = (uint8_t)(hi + 1); break; }
    }
    if (sh == 0 && (mu & 0x100fU) == 0x100fU) sh = 4;
    straight_hi[m] = sh;

    uint32_t sc = 0;
    int picked = 0;
    for (int r = 12; r >= 0 && picked < 5; r--) {
      if ((mu >> r) & 1U) { sc = (sc << 4) | (uint32_t)r; picked++; }
    }
    top5_score[m] = sc;
  }
}

static inline uint32_t eval7(uint8_t c0, uint8_t c1, const uint8_t *restrict b) {
  uint32_t suit_m[4] = {0, 0, 0, 0};
  uint8_t rcnt[13] = {0};
  uint8_t cards[7] = {c0, c1, b[0], b[1], b[2], b[3], b[4]};
  uint32_t all_ranks = 0;
  for (int i = 0; i < 7; i++) {
    unsigned r = cards[i] >> 2, s = cards[i] & 3U;
    uint32_t bit = 1U << r;
    suit_m[s] |= bit;
    all_ranks |= bit;
    rcnt[r]++;
  }
  for (int s = 0; s < 4; s++) {
    uint32_t sm = suit_m[s];
    if (__builtin_popcount(sm) >= 5) {
      uint8_t sf = straight_hi[sm];
      if (sf) return (8U << 20) | sf;
      return (5U << 20) | top5_score[sm];
    }
  }
  int quad = -1, trip1 = -1, trip2 = -1, pair1 = -1, pair2 = -1;
  for (int r = 12; r >= 0; r--) {
    uint8_t cnt = rcnt[r];
    if (cnt == 4) quad = r;
    else if (cnt == 3) { if (trip1 < 0) trip1 = r; else if (trip2 < 0) trip2 = r; }
    else if (cnt == 2) { if (pair1 < 0) pair1 = r; else if (pair2 < 0) pair2 = r; }
  }
  if (quad >= 0) {
    uint32_t rem = all_ranks ^ (1U << quad);
    return (7U << 20) | ((uint32_t)quad << 8) | ((top5_score[rem] >> 16) & 0xfU);
  }
  if (trip1 >= 0 && (trip2 >= 0 || pair1 >= 0)) {
    int p = trip2 > pair1 ? trip2 : pair1;
    return (6U << 20) | ((uint32_t)trip1 << 8) | (uint32_t)p;
  }
  uint8_t st = straight_hi[all_ranks];
  if (st) return (4U << 20) | st;
  if (trip1 >= 0) {
    uint32_t rem = all_ranks ^ (1U << trip1);
    return (3U << 20) | ((uint32_t)trip1 << 12) | (top5_score[rem] >> 8);
  }
  if (pair1 >= 0 && pair2 >= 0) {
    uint32_t rem = all_ranks ^ (1U << pair1) ^ (1U << pair2);
    return (2U << 20) | ((uint32_t)pair1 << 12) | ((uint32_t)pair2 << 8) | ((top5_score[rem] >> 16) & 0xfU);
  }
  if (pair1 >= 0) {
    uint32_t rem = all_ranks ^ (1U << pair1);
    return (1U << 20) | ((uint32_t)pair1 << 12) | (top5_score[rem] >> 8);
  }
  return top5_score[all_ranks];
}

int main(void) {
  uint64_t t0 = clock_ns();
  build_luts();
  uint8_t deck[52];
  for (size_t i = 0; i < 52; i++) deck[i] = (uint8_t)i;
  uint64_t wins[N_PLAYERS] = {0}, cat_hist[9] = {0};
  uint64_t rng = 0x9957e4a5401de001ULL, checksum = FNV_OFFSET;

  for (size_t deal = 0; deal < DEALS; deal++) {
    for (size_t i = 0; i < 17; i++) {
      rng = splitmix64(rng);
      size_t j = i + (size_t)(rng % (52 - i));
      uint8_t tmp = deck[i];
      deck[i] = deck[j];
      deck[j] = tmp;
    }
    uint32_t best_r = 0;
    size_t best_p = 0;
    for (size_t p = 0; p < N_PLAYERS; p++) {
      uint32_t r = eval7(deck[p * 2], deck[p * 2 + 1], deck + 12);
      cat_hist[r >> 20]++;
      if (r > best_r) { best_r = r; best_p = p; }
    }
    wins[best_p]++;
    if ((deal & 1023) == 0) checksum = fnv_mix(checksum, best_r);
  }
  for (int i = 0; i < N_PLAYERS; i++) checksum = fnv_mix(checksum, wins[i]);
  for (int i = 0; i < 9; i++) checksum = fnv_mix(checksum, cat_hist[i]);

  uint64_t t1 = clock_ns();
  printf("RESULT b0498_poker_holdem_equity checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
