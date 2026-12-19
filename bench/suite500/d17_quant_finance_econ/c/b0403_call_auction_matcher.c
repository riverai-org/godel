#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { TICKS = 512, ORDERS_PER_ROUND = 2048, ROUNDS = 600 };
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

static inline uint64_t u64_abs_diff(uint64_t a, uint64_t b) { return (a >= b) ? (a - b) : (b - a); }
static inline size_t usize_abs_diff(size_t a, size_t b) { return (a >= b) ? (a - b) : (b - a); }

typedef struct {
  uint8_t side;
  uint8_t is_market;
  uint16_t price;
  uint32_t qty;
} AuctionOrder;

typedef struct {
  size_t price;
  uint64_t matched_vol;
  uint64_t imbalance;
  uint64_t alloc_hash;
} ClearingResult;

static void generate_orders(AuctionOrder *restrict orders, size_t ref_px, uint64_t seed) {
  uint64_t rng = seed;
  for (size_t i = 0; i < ORDERS_PER_ROUND; i++) {
    rng = splitmix64(rng);
    uint8_t side = (uint8_t)(rng & 1ULL);
    uint8_t is_mkt = (((rng >> 2) & 31ULL) == 0) ? 1 : 0;
    size_t spread_a = (size_t)((rng >> 8) & 63ULL);
    size_t spread_b = (size_t)((rng >> 14) & 63ULL);
    size_t centered = (spread_a + spread_b) / 2;
    size_t p_raw = (side == 0) ? ((ref_px + 32 > centered) ? (ref_px + 32 - centered) : 0)
                               : ((ref_px + centered > 32) ? (ref_px + centered - 32) : 0);
    size_t px = (p_raw >= TICKS) ? (TICKS - 1) : p_raw;
    uint32_t qty = (uint32_t)((rng >> 22) & 255ULL) + 5U;
    orders[i] = (AuctionOrder){side, is_mkt, (uint16_t)px, qty};
  }
}

static ClearingResult clear_auction(const AuctionOrder *restrict orders,
                                    uint64_t *restrict bid_lvl, uint64_t *restrict ask_lvl,
                                    uint64_t *restrict cum_bid, uint64_t *restrict cum_ask,
                                    size_t ref_px) {
  memset(bid_lvl, 0, sizeof(uint64_t) * TICKS);
  memset(ask_lvl, 0, sizeof(uint64_t) * TICKS);
  uint64_t mkt_bid = 0, mkt_ask = 0;
  for (size_t i = 0; i < ORDERS_PER_ROUND; i++) {
    AuctionOrder o = orders[i];
    uint64_t q = (uint64_t)o.qty;
    if (o.side == 0) {
      if (o.is_market != 0) mkt_bid += q;
      else bid_lvl[(size_t)o.price & 511U] += q;
    } else {
      if (o.is_market != 0) mkt_ask += q;
      else ask_lvl[(size_t)o.price & 511U] += q;
    }
  }
  uint64_t run_b = mkt_bid;
  for (size_t rev = 0; rev < TICKS; rev++) {
    size_t p = TICKS - 1 - rev;
    run_b += bid_lvl[p];
    cum_bid[p] = run_b;
  }
  uint64_t run_a = mkt_ask;
  for (size_t p = 0; p < TICKS; p++) {
    run_a += ask_lvl[p];
    cum_ask[p] = run_a;
  }
  size_t best_p = ref_px;
  uint64_t best_vol = 0;
  uint64_t best_imb = UINT64_MAX;
  size_t best_dist = TICKS;
  for (size_t p = 0; p < TICKS; p++) {
    uint64_t db = cum_bid[p];
    uint64_t sa = cum_ask[p];
    uint64_t vol = (db < sa) ? db : sa;
    uint64_t imb = u64_abs_diff(db, sa);
    size_t dist = usize_abs_diff(p, ref_px);
    if (vol > best_vol || (vol == best_vol && imb < best_imb) ||
        (vol == best_vol && imb == best_imb && dist < best_dist)) {
      best_p = p;
      best_vol = vol;
      best_imb = imb;
      best_dist = dist;
    }
  }
  uint64_t rem_b = best_vol, rem_a = best_vol;
  uint64_t ah = FNV_OFFSET;
  for (int pass = 0; pass < 3; pass++) {
    for (size_t i = 0; i < ORDERS_PER_ROUND; i++) {
      AuctionOrder o = orders[i];
      size_t p = (size_t)o.price;
      uint64_t q = (uint64_t)o.qty;
      if (o.side == 0 && rem_b > 0) {
        bool elig = (pass == 0 && o.is_market != 0) ||
                    (pass == 1 && o.is_market == 0 && p > best_p) ||
                    (pass == 2 && o.is_market == 0 && p == best_p);
        if (elig) {
          uint64_t f = (q < rem_b) ? q : rem_b;
          rem_b -= f;
          ah = fnv_u64(ah, (((uint64_t)i) << 16) ^ f);
        }
      } else if (o.side != 0 && rem_a > 0) {
        bool elig = (pass == 0 && o.is_market != 0) ||
                    (pass == 1 && o.is_market == 0 && p < best_p) ||
                    (pass == 2 && o.is_market == 0 && p == best_p);
        if (elig) {
          uint64_t f = (q < rem_a) ? q : rem_a;
          rem_a -= f;
          ah = fnv_u64(ah, (((uint64_t)i) << 16) ^ f ^ 0x100000000ULL);
        }
      }
    }
  }
  return (ClearingResult){best_p, best_vol, best_imb, ah};
}

int main(void) {
  AuctionOrder *orders = (AuctionOrder *)malloc(sizeof(AuctionOrder) * ORDERS_PER_ROUND);
  uint64_t *bid_lvl = (uint64_t *)malloc(sizeof(uint64_t) * TICKS);
  uint64_t *ask_lvl = (uint64_t *)malloc(sizeof(uint64_t) * TICKS);
  uint64_t *cum_bid = (uint64_t *)malloc(sizeof(uint64_t) * TICKS);
  uint64_t *cum_ask = (uint64_t *)malloc(sizeof(uint64_t) * TICKS);

  uint64_t t0 = clock_ns();
  size_t ref_px = 256;
  uint64_t h = FNV_OFFSET;
  for (size_t r = 0; r < ROUNDS; r++) {
    generate_orders(orders, ref_px, 0x804ca11000000001ULL + (uint64_t)r * 0x9e3779b97f4a7c15ULL);
    ClearingResult res = clear_auction(orders, bid_lvl, ask_lvl, cum_bid, cum_ask, ref_px);
    ref_px = (res.price > 48 && res.price < TICKS - 48) ? res.price : 256;
    h = fnv_u64(h, (uint64_t)res.price);
    h = fnv_u64(h, res.matched_vol);
    h = fnv_u64(h, res.imbalance);
    h = fnv_u64(h, res.alloc_hash);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0403_call_auction_matcher checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(orders);
  free(bid_lvl);
  free(ask_lvl);
  free(cum_bid);
  free(cum_ask);
  return 0;
}
