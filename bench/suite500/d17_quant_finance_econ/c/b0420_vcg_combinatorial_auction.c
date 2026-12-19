#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

enum { ITEMS = 9, STATES = 512, BIDDERS = 10, BUNDLES_PER_BIDDER = 10, AUCTIONS = 160 };
static const uint64_t FNV_OFFSET = 14695981039346656037ULL;
static const uint64_t FNV_PRIME = 1099511628211ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

typedef struct {
  uint16_t mask;
  uint64_t value;
} Bid;

typedef struct {
  uint64_t welfare, total_payment, winners, alloc_hash;
} VcgOut;

typedef struct {
  Bid bids[BIDDERS * BUNDLES_PER_BIDDER];
  uint64_t dp_cur[STATES];
  uint64_t dp_nxt[STATES];
  uint16_t choice[BIDDERS * STATES];
  uint16_t win_mask[BIDDERS];
  uint64_t win_val[BIDDERS];
} VcgSolver;

static void generate_bids(VcgSolver *restrict sv, uint64_t seed) {
  uint64_t rng = seed;
  for (size_t b = 0; b < BIDDERS; b++) {
    size_t row = b * BUNDLES_PER_BIDDER;
    for (size_t k = 0; k < BUNDLES_PER_BIDDER; k++) {
      rng = splitmix64(rng);
      size_t m1 = 1U << (size_t)(rng & 7ULL);
      size_t m2 = 1U << (size_t)((rng >> 4) % ITEMS);
      size_t m3 = (((rng >> 10) & 1ULL) == 0) ? (1U << (size_t)((rng >> 12) % ITEMS)) : 0U;
      size_t mask = (m1 | m2 | m3) & (STATES - 1);
      uint64_t cnt = (uint64_t)__builtin_popcount((unsigned)mask);
      uint64_t val = cnt * cnt * 120ULL + ((rng >> 20) & 1023ULL) + 50ULL;
      sv->bids[row + k] = (Bid){(uint16_t)mask, val};
    }
  }
}

static uint64_t solve_welfare(VcgSolver *restrict sv, size_t skip_bidder, bool record_choice,
                              size_t *best_s_out) {
  memset(sv->dp_cur, 0, sizeof(sv->dp_cur));
  for (size_t b = 0; b < BIDDERS; b++) {
    memcpy(sv->dp_nxt, sv->dp_cur, sizeof(sv->dp_cur));
    if (record_choice) memset(&sv->choice[b * STATES], 0, sizeof(uint16_t) * STATES);
    if (b != skip_bidder) {
      const Bid *row = &sv->bids[b * BUNDLES_PER_BIDDER];
      for (size_t k = 0; k < BUNDLES_PER_BIDDER; k++) {
        size_t bmask = (size_t)row[k].mask;
        uint64_t bval = row[k].value;
        size_t comp = (STATES - 1) ^ bmask;
        for (size_t s = comp;; s = (s - 1) & comp) {
          uint64_t cand = sv->dp_cur[s] + bval;
          size_t ns = s | bmask;
          if (cand > sv->dp_nxt[ns]) {
            sv->dp_nxt[ns] = cand;
            if (record_choice) sv->choice[b * STATES + ns] = (uint16_t)(k + 1);
          }
          if (s == 0) break;
        }
      }
    }
    memcpy(sv->dp_cur, sv->dp_nxt, sizeof(sv->dp_cur));
  }
  uint64_t best_v = 0;
  size_t best_s = 0;
  for (size_t s = 0; s < STATES; s++) {
    if (sv->dp_cur[s] > best_v) {
      best_v = sv->dp_cur[s];
      best_s = s;
    }
  }
  *best_s_out = best_s;
  return best_v;
}

static VcgOut run_vcg(VcgSolver *restrict sv) {
  size_t best_s = 0;
  uint64_t w_star = solve_welfare(sv, BIDDERS, true, &best_s);
  size_t cur_s = best_s;
  uint64_t winners = 0, ah = FNV_OFFSET;
  for (size_t rev = 0; rev < BIDDERS; rev++) {
    size_t b = BIDDERS - 1 - rev;
    size_t ch = (size_t)sv->choice[b * STATES + cur_s];
    if (ch > 0) {
      Bid bid = sv->bids[b * BUNDLES_PER_BIDDER + (ch - 1)];
      sv->win_mask[b] = bid.mask;
      sv->win_val[b] = bid.value;
      cur_s ^= (size_t)bid.mask;
      winners++;
      ah = fnv_u64(ah, (((uint64_t)b) << 16) ^ (uint64_t)bid.mask);
    } else {
      sv->win_mask[b] = 0;
      sv->win_val[b] = 0;
    }
  }
  uint64_t total_pay = 0;
  for (size_t b = 0; b < BIDDERS; b++) {
    if (sv->win_mask[b] != 0) {
      size_t dummy = 0;
      uint64_t w_minus = solve_welfare(sv, b, false, &dummy);
      uint64_t others_in_star = w_star - sv->win_val[b];
      uint64_t pay_b = (w_minus > others_in_star) ? (w_minus - others_in_star) : 0ULL;
      total_pay += pay_b;
      ah = fnv_u64(ah, pay_b);
    }
  }
  return (VcgOut){w_star, total_pay, winners, ah};
}

int main(void) {
  VcgSolver sv;
  uint64_t t0 = clock_ns();
  uint64_t h = FNV_OFFSET;
  for (size_t a = 0; a < AUCTIONS; a++) {
    generate_bids(&sv, 0x8390c60000000001ULL + (uint64_t)a * 0x9e3779b97f4a7c15ULL);
    VcgOut out = run_vcg(&sv);
    h = fnv_u64(h, out.welfare);
    h = fnv_u64(h, out.total_payment);
    h = fnv_u64(h, out.winners);
    h = fnv_u64(h, out.alloc_hash);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0420_vcg_combinatorial_auction checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
