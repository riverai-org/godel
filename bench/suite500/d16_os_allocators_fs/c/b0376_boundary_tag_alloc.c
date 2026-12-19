#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 D16 (`b0376_boundary_tag_alloc`): Boundary-tag coalescing allocator (`dlmalloc`-style). */

enum {
  HEAP_WORDS = 32768,
  MIN_CHUNK = 4,
  NUM_BINS = 32,
  LIVE_SLOTS = 256,
  OPS_PER_ROUND = 10000,
  ROUNDS = 40
};

static const uint32_t CINUSE_BIT = 1U;
static const uint32_t SIZE_MASK = 0xfffffffcU;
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

static inline size_t bin_index(size_t words) {
  if (words < 20) return words - MIN_CHUNK;
  size_t v = words >> 3;
  size_t b = 16;
  while (v > 1 && b < NUM_BINS - 1) {
    v >>= 1;
    b++;
  }
  return b;
}

typedef struct {
  uint32_t mem[HEAP_WORDS];
  uint32_t bins[NUM_BINS];
  uint32_t binmap;
  uint64_t coalesces;
  uint64_t splits;
} BoundaryTagHeap;

static inline void write_free_tags(BoundaryTagHeap *restrict h, size_t pos, size_t words) {
  uint32_t tag = (uint32_t)words << 2;
  h->mem[pos] = tag;
  h->mem[pos + words - 1] = tag;
}

static inline void write_used_tags(BoundaryTagHeap *restrict h, size_t pos, size_t words) {
  uint32_t tag = ((uint32_t)words << 2) | CINUSE_BIT;
  h->mem[pos] = tag;
  h->mem[pos + words - 1] = tag;
}

static void link_free(BoundaryTagHeap *restrict h, size_t pos, size_t words) {
  size_t b = bin_index(words);
  uint32_t old = h->bins[b];
  h->mem[pos + 1] = NIL;
  h->mem[pos + 2] = old;
  if (old != NIL) h->mem[(size_t)old + 1] = (uint32_t)pos;
  h->bins[b] = (uint32_t)pos;
  h->binmap |= (1U << (uint32_t)b);
}

static void unlink_free(BoundaryTagHeap *restrict h, size_t pos, size_t words) {
  size_t b = bin_index(words);
  uint32_t prev = h->mem[pos + 1];
  uint32_t next = h->mem[pos + 2];
  if (next != NIL) h->mem[(size_t)next + 1] = prev;
  if (prev != NIL) {
    h->mem[(size_t)prev + 2] = next;
  } else {
    h->bins[b] = next;
    if (next == NIL) h->binmap &= ~(1U << (uint32_t)b);
  }
}

static void heap_reset(BoundaryTagHeap *restrict h) {
  h->binmap = 0;
  h->coalesces = 0;
  h->splits = 0;
  for (size_t i = 0; i < NUM_BINS; i++) h->bins[i] = NIL;
  h->mem[0] = (1U << 2) | CINUSE_BIT;
  h->mem[HEAP_WORDS - 1] = (1U << 2) | CINUSE_BIT;
  size_t body_words = HEAP_WORDS - 2;
  write_free_tags(h, 1, body_words);
  link_free(h, 1, body_words);
}

static uint32_t heap_alloc(BoundaryTagHeap *restrict h, size_t req0) {
  size_t req = (req0 + 2 < MIN_CHUNK) ? MIN_CHUNK : ((req0 + 3) & ~(size_t)1);
  size_t b0 = bin_index(req);
  uint32_t best_pos = NIL;
  size_t best_sz = HEAP_WORDS + 1;
  for (size_t b = b0; b < NUM_BINS; b++) {
    if ((h->binmap & (1U << (uint32_t)b)) == 0U) continue;
    uint32_t cur = h->bins[b];
    for (size_t steps = 0; steps < 24 && cur != NIL; steps++) {
      size_t cpos = (size_t)cur;
      size_t csz = (size_t)((h->mem[cpos] & SIZE_MASK) >> 2);
      if (csz >= req && csz < best_sz) {
        best_pos = cur;
        best_sz = csz;
        if (csz == req) break;
      }
      cur = h->mem[cpos + 2];
    }
    if (best_pos != NIL) break;
  }
  if (best_pos == NIL) return NIL;
  size_t pos = (size_t)best_pos;
  unlink_free(h, pos, best_sz);
  size_t rem = best_sz - req;
  if (rem >= MIN_CHUNK) {
    write_used_tags(h, pos, req);
    write_free_tags(h, pos + req, rem);
    link_free(h, pos + req, rem);
    h->splits++;
  } else {
    write_used_tags(h, pos, best_sz);
  }
  return (uint32_t)pos;
}

static void heap_free(BoundaryTagHeap *restrict h, uint32_t pos0) {
  size_t pos = (size_t)pos0;
  size_t sz = (size_t)((h->mem[pos] & SIZE_MASK) >> 2);
  uint32_t prev_foot = h->mem[pos - 1];
  if ((prev_foot & CINUSE_BIT) == 0U) {
    size_t psz = (size_t)((prev_foot & SIZE_MASK) >> 2);
    size_t ppos = pos - psz;
    unlink_free(h, ppos, psz);
    pos = ppos;
    sz += psz;
    h->coalesces++;
  }
  uint32_t next_head = h->mem[pos + sz];
  if ((next_head & CINUSE_BIT) == 0U) {
    size_t nsz = (size_t)((next_head & SIZE_MASK) >> 2);
    unlink_free(h, pos + sz, nsz);
    sz += nsz;
    h->coalesces++;
  }
  write_free_tags(h, pos, sz);
  link_free(h, pos, sz);
}

static uint32_t heap_try_expand(BoundaryTagHeap *restrict h, uint32_t pos0, size_t extra) {
  size_t pos = (size_t)pos0;
  size_t sz = (size_t)((h->mem[pos] & SIZE_MASK) >> 2);
  uint32_t next_head = h->mem[pos + sz];
  if ((next_head & CINUSE_BIT) == 0U) {
    size_t nsz = (size_t)((next_head & SIZE_MASK) >> 2);
    if (nsz >= extra) {
      unlink_free(h, pos + sz, nsz);
      size_t rem = nsz - extra;
      if (rem >= MIN_CHUNK) {
        write_used_tags(h, pos, sz + extra);
        write_free_tags(h, pos + sz + extra, rem);
        link_free(h, pos + sz + extra, rem);
      } else {
        write_used_tags(h, pos, sz + nsz);
      }
      return pos0;
    }
  }
  heap_free(h, pos0);
  return heap_alloc(h, sz + extra);
}

static uint64_t run_dlmalloc_round(BoundaryTagHeap *restrict h, uint32_t *restrict live, uint64_t seed) {
  heap_reset(h);
  for (size_t i = 0; i < LIVE_SLOTS; i++) live[i] = NIL;
  uint64_t rng = seed;
  uint64_t hash = 0xcbf29ce484222325ULL;
  for (size_t step = 0; step < OPS_PER_ROUND; step++) {
    rng = splitmix64(rng);
    size_t slot = (size_t)rng & (LIVE_SLOTS - 1);
    uint32_t cur = live[slot];
    uint64_t op = (rng >> 10) & 7ULL;
    if (cur != NIL && op < 4ULL) {
      uint64_t tag = (uint64_t)h->mem[cur];
      heap_free(h, cur);
      live[slot] = NIL;
      hash = (hash ^ (tag + (uint64_t)step)) * 0x100000001b3ULL;
    } else if (cur != NIL && op == 4ULL) {
      size_t extra = ((size_t)(rng >> 16) & 30U) + 2;
      uint32_t np = heap_try_expand(h, cur, extra);
      live[slot] = np;
      hash = (hash ^ ((uint64_t)np ^ ((uint64_t)extra << 18))) * 0x100000001b3ULL;
    } else {
      if (cur != NIL) {
        heap_free(h, cur);
        live[slot] = NIL;
      }
      size_t req = ((size_t)(rng >> 18) & 127U) + 4;
      uint32_t p = heap_alloc(h, req);
      live[slot] = p;
      hash = (hash ^ ((uint64_t)p + ((uint64_t)req << 16))) * 0x100000001b3ULL;
    }
  }
  for (size_t i = 0; i < LIVE_SLOTS; i++) {
    if (live[i] != NIL) {
      heap_free(h, live[i]);
      live[i] = NIL;
    }
  }
  return hash ^ h->coalesces ^ (h->splits << 16) ^ ((uint64_t)h->mem[1] << 32);
}

int main(void) {
  BoundaryTagHeap *heap = (BoundaryTagHeap *)calloc(1, sizeof(BoundaryTagHeap));
  uint32_t *live = (uint32_t *)malloc(LIVE_SLOTS * sizeof(uint32_t));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x13198a2e03707344ULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    uint64_t h = run_dlmalloc_round(heap, live, 0x754d0001ULL + (uint64_t)r * 0x94d049bbULL);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0376_boundary_tag_alloc checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(live);
  free(heap);
  return 0;
}
