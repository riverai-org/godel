#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { SEMI_SZ = 4096, N_ROOTS = 64, TAG_LIVE = 1, TAG_FWD = 2 };
static const uint16_t NIL = 0xffffU;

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

typedef struct { uint8_t tag; uint16_t c0, c1, fwd; uint64_t val; } Cell;

typedef struct {
  Cell space0[SEMI_SZ], space1[SEMI_SZ];
  bool from_is_0;
  size_t free_ptr;
  uint16_t roots[N_ROOTS];
  uint64_t collections, copied_total;
} CheneyGc;

static inline uint16_t ch_evac(Cell *restrict from, Cell *restrict to, uint16_t ptr, size_t *restrict to_free) {
  if (ptr == NIL) return NIL;
  Cell *obj = &from[ptr];
  if (obj->tag == TAG_FWD) return obj->fwd;
  uint16_t dst = (uint16_t)(*to_free)++;
  to[dst] = (Cell){TAG_LIVE, obj->c0, obj->c1, NIL, obj->val};
  obj->tag = TAG_FWD;
  obj->fwd = dst;
  return dst;
}

static void ch_collect(CheneyGc *restrict gc) {
  Cell *restrict from = gc->from_is_0 ? gc->space0 : gc->space1;
  Cell *restrict to = gc->from_is_0 ? gc->space1 : gc->space0;
  size_t to_free = 0;
  for (size_t r = 0; r < N_ROOTS; r++) gc->roots[r] = ch_evac(from, to, gc->roots[r], &to_free);
  for (size_t scan = 0; scan < to_free; scan++) {
    to[scan].c0 = ch_evac(from, to, to[scan].c0, &to_free);
    to[scan].c1 = ch_evac(from, to, to[scan].c1, &to_free);
  }
  gc->from_is_0 = !gc->from_is_0;
  gc->free_ptr = to_free;
  gc->collections++;
  gc->copied_total += (uint64_t)to_free;
}

static inline uint16_t ch_alloc(CheneyGc *restrict gc, uint16_t c0, uint16_t c1, uint64_t val) {
  if (gc->free_ptr >= SEMI_SZ) {
    ch_collect(gc);
    if (gc->free_ptr >= SEMI_SZ) return NIL;
  }
  size_t id = gc->free_ptr++;
  Cell *sp = gc->from_is_0 ? gc->space0 : gc->space1;
  sp[id] = (Cell){TAG_LIVE, c0, c1, NIL, val};
  return (uint16_t)id;
}

static uint64_t ch_run(CheneyGc *restrict gc, uint64_t seed0) {
  gc->from_is_0 = true; gc->free_ptr = 0; gc->collections = 0; gc->copied_total = 0;
  for (size_t r = 0; r < N_ROOTS; r++) gc->roots[r] = NIL;
  uint64_t rng = seed0;
  for (size_t r = 0; r < N_ROOTS; r++) { rng = splitmix64(rng); gc->roots[r] = ch_alloc(gc, NIL, NIL, rng); }
  for (size_t step = 0; step < 320000; step++) {
    rng = splitmix64(rng);
    size_t r0 = (size_t)(rng & 63ULL), r1 = (size_t)((rng >> 8) & 63ULL), r2 = (size_t)((rng >> 16) & 63ULL);
    uint16_t c0 = ((rng & 3ULL) == 0ULL) ? gc->roots[r0] : NIL;
    uint16_t c1 = ((rng & 15ULL) == 0ULL) ? gc->roots[r1] : NIL;
    uint16_t node = ch_alloc(gc, c0, c1, rng);
    if (node != NIL) {
      if ((rng & 7ULL) == 0ULL) gc->roots[r2] = node;
      else if ((rng & 15ULL) == 1ULL && gc->roots[r2] != NIL) {
        Cell *sp = gc->from_is_0 ? gc->space0 : gc->space1;
        if ((rng & 16ULL) == 0ULL) sp[gc->roots[r2]].c0 = node; else sp[gc->roots[r2]].c1 = node;
      }
    }
    if ((step & 15U) == 15U) gc->roots[r0] = NIL;
  }
  ch_collect(gc);
  const Cell *restrict sp = gc->from_is_0 ? gc->space0 : gc->space1;
  uint64_t lh = 0;
  for (size_t i = 0; i < gc->free_ptr; i++) lh = (lh ^ sp[i].val) * 0x100000001b3ULL;
  return lh ^ (gc->collections * 0x9e3779b97f4a7c15ULL) ^ (gc->copied_total * 31ULL);
}

int main(void) {
  CheneyGc *gc = (CheneyGc *)calloc(1, sizeof(CheneyGc));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 8; round++) {
    uint64_t h = ch_run(gc, 0x285c4e0000000285ULL + (uint64_t)round * 0x517cc1b727220a95ULL);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0136_cheney_copying_gc checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(gc);
  return 0;
}
