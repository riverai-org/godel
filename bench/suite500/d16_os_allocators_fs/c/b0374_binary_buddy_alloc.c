#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 D16 (`b0374_binary_buddy_alloc`): Binary buddy page frame allocator. */

enum {
  MAX_ORDER = 12,
  NUM_ORDERS = 13,
  NUM_PAGES = 4096,
  LIVE_SLOTS = 512,
  OPS_PER_ROUND = 16000,
  ROUNDS = 70
};

static const uint32_t NIL = 0xffffffffU;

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
  uint32_t heads[NUM_ORDERS];
  uint32_t prev[NUM_PAGES];
  uint32_t next[NUM_PAGES];
  uint8_t order_of[NUM_PAGES];
  uint8_t is_free[NUM_PAGES];
  size_t free_pages;
} BuddyAlloc;

static inline void buddy_push(BuddyAlloc *restrict b, size_t ord, uint32_t pfn) {
  uint32_t old = b->heads[ord];
  b->prev[pfn] = NIL;
  b->next[pfn] = old;
  if (old != NIL) b->prev[old] = pfn;
  b->heads[ord] = pfn;
  b->order_of[pfn] = (uint8_t)ord;
  b->is_free[pfn] = 1;
}

static inline void buddy_remove(BuddyAlloc *restrict b, size_t ord, uint32_t pfn) {
  uint32_t p = b->prev[pfn];
  uint32_t n = b->next[pfn];
  if (n != NIL) b->prev[n] = p;
  if (p != NIL) {
    b->next[p] = n;
  } else {
    b->heads[ord] = n;
  }
  b->prev[pfn] = NIL;
  b->next[pfn] = NIL;
  b->is_free[pfn] = 0;
}

static void buddy_reset(BuddyAlloc *restrict b) {
  for (size_t i = 0; i < NUM_ORDERS; i++) b->heads[i] = NIL;
  for (size_t i = 0; i < NUM_PAGES; i++) {
    b->prev[i] = NIL;
    b->next[i] = NIL;
    b->order_of[i] = 0;
    b->is_free[i] = 0;
  }
  b->free_pages = NUM_PAGES;
  buddy_push(b, MAX_ORDER, 0U);
}

static uint32_t buddy_alloc(BuddyAlloc *restrict b, size_t req_ord) {
  size_t found = NUM_ORDERS;
  for (size_t o = req_ord; o < NUM_ORDERS; o++) {
    if (b->heads[o] != NIL) {
      found = o;
      break;
    }
  }
  if (found == NUM_ORDERS) return NIL;
  uint32_t pfn = b->heads[found];
  buddy_remove(b, found, pfn);
  size_t ord = found;
  while (ord > req_ord) {
    ord--;
    uint32_t buddy = pfn + (1U << (uint32_t)ord);
    buddy_push(b, ord, buddy);
  }
  b->order_of[pfn] = (uint8_t)req_ord;
  b->free_pages -= (1ULL << req_ord);
  return pfn;
}

static void buddy_free(BuddyAlloc *restrict b, uint32_t pfn, size_t ord0) {
  size_t ord = ord0;
  b->free_pages += (1ULL << ord0);
  while (ord < MAX_ORDER) {
    uint32_t buddy = pfn ^ (1U << (uint32_t)ord);
    if (b->is_free[buddy] == 1U && (size_t)b->order_of[buddy] == ord) {
      buddy_remove(b, ord, buddy);
      if (buddy < pfn) pfn = buddy;
      ord++;
    } else {
      break;
    }
  }
  buddy_push(b, ord, pfn);
}

static uint64_t run_buddy_round(BuddyAlloc *restrict b, uint32_t *restrict live_pfn,
                                uint8_t *restrict live_ord, uint64_t seed) {
  buddy_reset(b);
  for (size_t i = 0; i < LIVE_SLOTS; i++) {
    live_pfn[i] = NIL;
    live_ord[i] = 0;
  }
  uint64_t rng = seed;
  uint64_t hash = 0xcbf29ce484222325ULL;
  for (size_t step = 0; step < OPS_PER_ROUND; step++) {
    rng = splitmix64(rng);
    size_t slot = (size_t)rng & (LIVE_SLOTS - 1);
    uint32_t cur = live_pfn[slot];
    if (cur != NIL && ((rng >> 11) & 3ULL) != 0ULL) {
      size_t ord = (size_t)live_ord[slot];
      buddy_free(b, cur, ord);
      live_pfn[slot] = NIL;
      hash = (hash ^ ((uint64_t)cur + ((uint64_t)ord << 16) + (uint64_t)step)) * 0x100000001b3ULL;
    } else {
      if (cur != NIL) {
        buddy_free(b, cur, (size_t)live_ord[slot]);
        live_pfn[slot] = NIL;
      }
      uint64_t r = (rng >> 16) & 63ULL;
      size_t ord = (r < 24) ? 0 : (r < 40) ? 1 : (r < 50) ? 2 : (r < 56) ? 3 : (r < 60) ? 4 : (r < 62) ? 5 : 6;
      uint32_t pfn = buddy_alloc(b, ord);
      live_pfn[slot] = pfn;
      live_ord[slot] = (uint8_t)ord;
      uint64_t tag = (pfn == NIL) ? 0xbeefULL : ((uint64_t)pfn ^ ((uint64_t)b->free_pages << 16));
      hash = (hash ^ tag) * 0x100000001b3ULL;
    }
  }
  for (size_t i = 0; i < LIVE_SLOTS; i++) {
    if (live_pfn[i] != NIL) {
      buddy_free(b, live_pfn[i], (size_t)live_ord[i]);
      live_pfn[i] = NIL;
    }
  }
  return hash ^ (uint64_t)b->free_pages ^ ((uint64_t)b->heads[MAX_ORDER] << 24);
}

int main(void) {
  BuddyAlloc *buddy = (BuddyAlloc *)calloc(1, sizeof(BuddyAlloc));
  uint32_t *live_pfn = (uint32_t *)malloc(LIVE_SLOTS * sizeof(uint32_t));
  uint8_t *live_ord = (uint8_t *)malloc(LIVE_SLOTS * sizeof(uint8_t));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x243f6a8885a308d3ULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    uint64_t h = run_buddy_round(buddy, live_pfn, live_ord, 0x752b0001ULL + (uint64_t)r * 0x517cc1b7ULL);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0374_binary_buddy_alloc checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(live_ord);
  free(live_pfn);
  free(buddy);
  return 0;
}
