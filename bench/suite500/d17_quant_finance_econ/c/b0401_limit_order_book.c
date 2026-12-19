#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { LEVELS = 2048, MAX_ORDERS = 65536, ORDER_MASK = 65535, EVENTS = 240000 };
static const uint32_t NONE_IDX = 0xffffffffU;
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
  uint32_t price;
  uint32_t qty;
  uint8_t side;
  uint8_t active;
  uint32_t prev;
  uint32_t next;
} OrderNode;

typedef struct {
  uint32_t head;
  uint32_t tail;
  uint64_t qty;
} PriceLevel;

typedef struct {
  OrderNode *restrict orders;
  PriceLevel *restrict bids;
  PriceLevel *restrict asks;
  size_t best_bid;
  size_t best_ask;
  uint64_t fills;
  uint64_t traded_qty;
  uint64_t traded_notional;
  uint64_t rejected_fok;
  uint64_t checksum;
} MatchBook;

static inline void refresh_best_bid(MatchBook *restrict b) {
  size_t p = b->best_bid;
  if (p >= LEVELS) p = LEVELS - 1;
  while (p > 0 && b->bids[p].qty == 0) p--;
  b->best_bid = p;
}

static inline void refresh_best_ask(MatchBook *restrict b) {
  size_t p = b->best_ask;
  while (p < LEVELS && b->asks[p].qty == 0) p++;
  b->best_ask = p;
}

static void unlink_order(MatchBook *restrict b, size_t slot) {
  if (slot >= MAX_ORDERS) return;
  OrderNode ord = b->orders[slot];
  if (ord.active == 0) return;
  size_t p = (size_t)ord.price;
  if (p >= LEVELS) return;
  uint32_t prev = ord.prev;
  uint32_t next = ord.next;
  if (prev != NONE_IDX && (size_t)prev < MAX_ORDERS) b->orders[prev].next = next;
  if (next != NONE_IDX && (size_t)next < MAX_ORDERS) b->orders[next].prev = prev;
  if (ord.side == 0) {
    PriceLevel *lv = &b->bids[p];
    if (lv->head == (uint32_t)slot) lv->head = next;
    if (lv->tail == (uint32_t)slot) lv->tail = prev;
    lv->qty = (lv->qty >= (uint64_t)ord.qty) ? (lv->qty - (uint64_t)ord.qty) : 0;
    if (p == b->best_bid && lv->qty == 0) refresh_best_bid(b);
  } else {
    PriceLevel *lv = &b->asks[p];
    if (lv->head == (uint32_t)slot) lv->head = next;
    if (lv->tail == (uint32_t)slot) lv->tail = prev;
    lv->qty = (lv->qty >= (uint64_t)ord.qty) ? (lv->qty - (uint64_t)ord.qty) : 0;
    if (p == b->best_ask && lv->qty == 0) refresh_best_ask(b);
  }
  b->orders[slot] = (OrderNode){0, 0, 0, 0, NONE_IDX, NONE_IDX};
}

static void link_resting(MatchBook *restrict b, size_t slot, uint8_t side, size_t price,
                         uint32_t qty) {
  if (slot >= MAX_ORDERS || price >= LEVELS || qty == 0) return;
  if (b->orders[slot].active != 0) unlink_order(b, slot);
  uint32_t slot32 = (uint32_t)slot;
  if (side == 0) {
    PriceLevel *lv = &b->bids[price];
    uint32_t old_tail = lv->tail;
    b->orders[slot] = (OrderNode){(uint32_t)price, qty, 0, 1, old_tail, NONE_IDX};
    if (old_tail != NONE_IDX && (size_t)old_tail < MAX_ORDERS) {
      b->orders[old_tail].next = slot32;
    } else {
      lv->head = slot32;
    }
    lv->tail = slot32;
    lv->qty += (uint64_t)qty;
    if (price > b->best_bid || b->bids[b->best_bid].qty == 0) b->best_bid = price;
  } else {
    PriceLevel *lv = &b->asks[price];
    uint32_t old_tail = lv->tail;
    b->orders[slot] = (OrderNode){(uint32_t)price, qty, 1, 1, old_tail, NONE_IDX};
    if (old_tail != NONE_IDX && (size_t)old_tail < MAX_ORDERS) {
      b->orders[old_tail].next = slot32;
    } else {
      lv->head = slot32;
    }
    lv->tail = slot32;
    lv->qty += (uint64_t)qty;
    if (price < b->best_ask) b->best_ask = price;
  }
}

static bool can_fill_all(const MatchBook *restrict b, uint8_t side, size_t limit_price,
                         uint32_t need) {
  uint64_t avail = 0;
  uint64_t target = (uint64_t)need;
  if (side == 0) {
    for (size_t p = b->best_ask; p < LEVELS && p <= limit_price && avail < target; p++) {
      avail += b->asks[p].qty;
    }
  } else {
    size_t p = b->best_bid;
    if (p >= LEVELS) return false;
    while (p >= limit_price && avail < target) {
      avail += b->bids[p].qty;
      if (p == 0) break;
      p--;
    }
  }
  return avail >= target;
}

static uint32_t sweep_aggressive(MatchBook *restrict b, uint8_t side, size_t limit_price,
                                 uint32_t rem) {
  if (side == 0) {
    size_t budget = 512;
    while (rem > 0 && b->best_ask < LEVELS && b->best_ask <= limit_price && budget > 0) {
      budget--;
      size_t p = b->best_ask;
      uint32_t head = b->asks[p].head;
      if (head == NONE_IDX || (size_t)head >= MAX_ORDERS) {
        b->asks[p].qty = 0;
        refresh_best_ask(b);
      } else {
        size_t hidx = (size_t)head;
        uint32_t resting = b->orders[hidx].qty;
        uint32_t fill = (rem < resting) ? rem : resting;
        rem -= fill;
        b->fills++;
        b->traded_qty += (uint64_t)fill;
        b->traded_notional += (uint64_t)fill * (uint64_t)p;
        b->checksum = fnv_u64(b->checksum, (((uint64_t)p) << 20) ^ (uint64_t)fill);
        if (fill == resting) {
          unlink_order(b, hidx);
        } else {
          b->orders[hidx].qty = resting - fill;
          b->asks[p].qty -= (uint64_t)fill;
        }
      }
    }
  } else {
    size_t budget = 512;
    while (rem > 0 && b->best_bid < LEVELS && b->bids[b->best_bid].qty > 0 &&
           b->best_bid >= limit_price && budget > 0) {
      budget--;
      size_t p = b->best_bid;
      uint32_t head = b->bids[p].head;
      if (head == NONE_IDX || (size_t)head >= MAX_ORDERS) {
        b->bids[p].qty = 0;
        refresh_best_bid(b);
      } else {
        size_t hidx = (size_t)head;
        uint32_t resting = b->orders[hidx].qty;
        uint32_t fill = (rem < resting) ? rem : resting;
        rem -= fill;
        b->fills++;
        b->traded_qty += (uint64_t)fill;
        b->traded_notional += (uint64_t)fill * (uint64_t)p;
        b->checksum =
            fnv_u64(b->checksum, (((uint64_t)p) << 20) ^ (uint64_t)fill ^ 0x100000000ULL);
        if (fill == resting) {
          unlink_order(b, hidx);
        } else {
          b->orders[hidx].qty = resting - fill;
          b->bids[p].qty -= (uint64_t)fill;
        }
      }
    }
  }
  return rem;
}

static void submit_order(MatchBook *restrict b, size_t slot, uint8_t side, size_t price,
                         uint32_t qty, uint8_t tif) {
  if (tif == 2) {
    if (!can_fill_all(b, side, price, qty)) {
      b->rejected_fok++;
      return;
    }
    (void)sweep_aggressive(b, side, price, qty);
  } else if (tif == 1) {
    (void)sweep_aggressive(b, side, price, qty);
  } else {
    uint32_t rem = sweep_aggressive(b, side, price, qty);
    if (rem > 0) link_resting(b, slot, side, price, rem);
  }
}

static void modify_order(MatchBook *restrict b, size_t slot, size_t new_price, uint32_t new_qty) {
  if (slot >= MAX_ORDERS || new_price >= LEVELS) return;
  OrderNode ord = b->orders[slot];
  if (ord.active == 0) return;
  if (new_qty == 0) {
    unlink_order(b, slot);
    return;
  }
  size_t cur_p = (size_t)ord.price;
  if (cur_p == new_price && new_qty <= ord.qty) {
    uint64_t delta = (uint64_t)(ord.qty - new_qty);
    b->orders[slot].qty = new_qty;
    if (ord.side == 0) {
      b->bids[cur_p].qty -= delta;
    } else {
      b->asks[cur_p].qty -= delta;
    }
  } else {
    uint8_t side = ord.side;
    unlink_order(b, slot);
    submit_order(b, slot, side, new_price, new_qty, 0);
  }
}

int main(void) {
  MatchBook book;
  book.orders = (OrderNode *)malloc(sizeof(OrderNode) * MAX_ORDERS);
  book.bids = (PriceLevel *)malloc(sizeof(PriceLevel) * LEVELS);
  book.asks = (PriceLevel *)malloc(sizeof(PriceLevel) * LEVELS);
  for (size_t i = 0; i < MAX_ORDERS; i++) book.orders[i] = (OrderNode){0, 0, 0, 0, NONE_IDX, NONE_IDX};
  for (size_t i = 0; i < LEVELS; i++) {
    book.bids[i] = (PriceLevel){NONE_IDX, NONE_IDX, 0};
    book.asks[i] = (PriceLevel){NONE_IDX, NONE_IDX, 0};
  }
  book.best_bid = 0;
  book.best_ask = LEVELS;
  book.fills = 0;
  book.traded_qty = 0;
  book.traded_notional = 0;
  book.rejected_fok = 0;
  book.checksum = FNV_OFFSET;

  uint64_t t0 = clock_ns();
  uint64_t rng = 0x8010beef12345678ULL;
  size_t mid = 1024;
  size_t next_slot = 0;
  for (size_t step = 0; step < EVENTS; step++) {
    rng = splitmix64(rng);
    if ((rng & 31ULL) == 0) {
      size_t drift = (size_t)((rng >> 8) & 3ULL);
      if (drift == 0 && mid > 128) mid--;
      else if (drift == 1 && mid < LEVELS - 128) mid++;
    }
    uint64_t op = (rng >> 12) & 15ULL;
    uint8_t side = (uint8_t)((rng >> 16) & 1ULL);
    size_t offset = (size_t)((rng >> 18) & 31ULL);
    uint32_t qty = (uint32_t)((rng >> 24) & 63ULL) + 1U;
    if (op < 8) {
      size_t raw_p = (side == 0) ? ((mid + 4 > offset) ? (mid + 4 - offset) : 1)
                                 : ((mid + offset > 4) ? (mid + offset - 4) : 1);
      size_t price = (raw_p >= LEVELS) ? (LEVELS - 1) : raw_p;
      size_t slot = next_slot & ORDER_MASK;
      next_slot++;
      submit_order(&book, slot, side, price, qty, 0);
    } else if (op < 11) {
      size_t target = (size_t)(rng >> 32) & ORDER_MASK;
      unlink_order(&book, target);
    } else if (op < 13) {
      size_t target = (size_t)(rng >> 32) & ORDER_MASK;
      size_t new_p = (side == 0) ? (mid - (offset & 7)) : (mid + (offset & 7));
      modify_order(&book, target, new_p, qty);
    } else if (op == 13) {
      size_t lim = (side == 0) ? (LEVELS - 1) : 0;
      (void)sweep_aggressive(&book, side, lim, qty * 2U);
    } else if (op == 14) {
      size_t lim = (side == 0) ? (mid + 8) : (mid - 8);
      submit_order(&book, 0, side, lim, qty * 2U, 1);
    } else {
      size_t lim = (side == 0) ? (mid + 10) : (mid - 10);
      submit_order(&book, 0, side, lim, qty * 3U, 2);
    }
    if ((step & 1023) == 1023) {
      book.checksum = fnv_u64(book.checksum, (((uint64_t)book.best_bid) << 16) ^ (uint64_t)book.best_ask);
    }
  }
  uint64_t h = book.checksum;
  h = fnv_u64(h, book.fills);
  h = fnv_u64(h, book.traded_qty);
  h = fnv_u64(h, book.traded_notional);
  h = fnv_u64(h, book.rejected_fok);
  uint64_t t1 = clock_ns();

  printf("RESULT b0401_limit_order_book checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(book.orders);
  free(book.bids);
  free(book.asks);
  return 0;
}
