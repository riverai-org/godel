#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 D16 (`b0378_tricolor_mark_sweep`): Tri-color incremental mark-sweep garbage collector. */

enum {
  MAX_OBJS = 8192,
  ROOTS = 64,
  WHITE = 0,
  GRAY = 1,
  BLACK = 2,
  FREE_OBJ = 3,
  PHASE_MARK = 0,
  PHASE_SWEEP = 1,
  ROUNDS = 12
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
  uint8_t color;
  uint32_t tag;
  uint32_t f0;
  uint32_t f1;
  uint32_t f2;
  uint32_t f3;
} GcObj;

typedef struct {
  GcObj objs[MAX_OBJS];
  uint32_t roots[ROOTS];
  uint32_t free_list[MAX_OBJS];
  size_t free_top;
  uint32_t gray_stack[MAX_OBJS * 2];
  size_t gray_top;
  uint8_t phase;
  size_t sweep_cursor;
  size_t live_count;
  uint64_t total_marked;
  uint64_t total_swept;
  uint64_t barrier_hits;
} TriColorGc;

static void gc_reset(TriColorGc *restrict g) {
  g->free_top = MAX_OBJS;
  for (size_t i = 0; i < MAX_OBJS; i++) {
    g->free_list[i] = (uint32_t)(MAX_OBJS - 1 - i);
    g->objs[i] = (GcObj){FREE_OBJ, 0, NIL, NIL, NIL, NIL};
  }
  for (size_t i = 0; i < ROOTS; i++) g->roots[i] = NIL;
  g->gray_top = 0;
  g->phase = PHASE_MARK;
  g->sweep_cursor = 0;
  g->live_count = 0;
  g->total_marked = 0;
  g->total_swept = 0;
  g->barrier_hits = 0;
}

static inline void gc_shade(TriColorGc *restrict g, uint32_t id) {
  if (id != NIL && g->objs[id].color == WHITE) {
    g->objs[id].color = GRAY;
    g->gray_stack[g->gray_top++] = id;
  }
}

static void gc_start_cycle(TriColorGc *restrict g) {
  g->phase = PHASE_MARK;
  g->gray_top = 0;
  for (size_t i = 0; i < ROOTS; i++) gc_shade(g, g->roots[i]);
}

static void gc_step(TriColorGc *restrict g, size_t budget) {
  if (g->phase == PHASE_MARK) {
    for (size_t s = 0; s < budget; s++) {
      if (g->gray_top == 0) {
        g->phase = PHASE_SWEEP;
        g->sweep_cursor = 0;
        break;
      }
      uint32_t id = g->gray_stack[--g->gray_top];
      if (g->objs[id].color == GRAY) {
        g->objs[id].color = BLACK;
        g->total_marked++;
        GcObj o = g->objs[id];
        gc_shade(g, o.f0);
        gc_shade(g, o.f1);
        gc_shade(g, o.f2);
        gc_shade(g, o.f3);
      }
    }
  } else {
    size_t end = g->sweep_cursor + budget * 4;
    if (end > MAX_OBJS) end = MAX_OBJS;
    for (size_t i = g->sweep_cursor; i < end; i++) {
      uint8_t c = g->objs[i].color;
      if (c == WHITE) {
        g->objs[i].color = FREE_OBJ;
        g->free_list[g->free_top++] = (uint32_t)i;
        g->live_count--;
        g->total_swept++;
      } else if (c == BLACK) {
        g->objs[i].color = WHITE;
      }
    }
    g->sweep_cursor = end;
    if (g->sweep_cursor >= MAX_OBJS) gc_start_cycle(g);
  }
}

static void gc_finish_cycle(TriColorGc *restrict g) {
  for (size_t k = 0; k < 32; k++) {
    if (g->phase == PHASE_MARK) {
      gc_step(g, MAX_OBJS);
    } else {
      gc_step(g, MAX_OBJS);
      if (g->phase == PHASE_MARK) break;
    }
  }
}

static uint32_t gc_alloc(TriColorGc *restrict g, uint32_t tag) {
  if (g->free_top == 0) gc_finish_cycle(g);
  if (g->free_top == 0) return NIL;
  uint32_t id = g->free_list[--g->free_top];
  uint8_t col = (g->phase == PHASE_SWEEP && (size_t)id < g->sweep_cursor) ? WHITE : GRAY;
  g->objs[id] = (GcObj){col, tag, NIL, NIL, NIL, NIL};
  if (col == GRAY) g->gray_stack[g->gray_top++] = id;
  g->live_count++;
  return id;
}

static inline void gc_write_field(TriColorGc *restrict g, uint32_t src, size_t slot, uint32_t dst) {
  if (src == NIL) return;
  if (slot == 0) g->objs[src].f0 = dst;
  else if (slot == 1) g->objs[src].f1 = dst;
  else if (slot == 2) g->objs[src].f2 = dst;
  else g->objs[src].f3 = dst;
  if (g->phase == PHASE_MARK && g->objs[src].color == BLACK && dst != NIL) {
    if (g->objs[dst].color == WHITE) {
      gc_shade(g, dst);
      g->barrier_hits++;
    }
  }
}

static uint64_t run_gc_round(TriColorGc *restrict gc, uint64_t seed) {
  gc_reset(gc);
  uint64_t rng = seed;
  for (size_t i = 0; i < ROOTS; i++) {
    rng = splitmix64(rng);
    gc->roots[i] = gc_alloc(gc, (uint32_t)(rng & 0xffffULL));
  }
  gc_start_cycle(gc);
  uint64_t hash = 0xcbf29ce484222325ULL;
  for (size_t step = 0; step < 24000; step++) {
    rng = splitmix64(rng);
    uint64_t op = rng & 7ULL;
    size_t ridx = (size_t)(rng >> 4) & (ROOTS - 1);
    uint32_t base = gc->roots[ridx];
    if (op < 3ULL) {
      uint32_t child = gc_alloc(gc, (uint32_t)(rng >> 16) ^ (uint32_t)step);
      size_t fslot = (size_t)(rng >> 12) & 3U;
      if (base != NIL) gc_write_field(gc, base, fslot, child);
      else gc->roots[ridx] = child;
      hash = (hash ^ ((uint64_t)child + (uint64_t)gc->live_count)) * 0x100000001b3ULL;
    } else if (op < 6ULL && base != NIL) {
      uint32_t sub = gc->objs[base].f0;
      size_t r2 = (size_t)(rng >> 10) & (ROOTS - 1);
      uint32_t target = gc->roots[r2];
      size_t fslot = (size_t)(rng >> 14) & 3U;
      if (sub != NIL) gc_write_field(gc, sub, fslot, target);
      else gc_write_field(gc, base, fslot, target);
    } else {
      gc->roots[ridx] = gc_alloc(gc, (uint32_t)(rng >> 20));
    }
    if ((step & 15U) == 15U) gc_step(gc, 48);
  }
  gc_finish_cycle(gc);
  return hash ^ gc->total_marked ^ (gc->total_swept << 16) ^ (gc->barrier_hits << 32) ^
         (uint64_t)gc->live_count;
}

int main(void) {
  TriColorGc *gc = (TriColorGc *)calloc(1, sizeof(TriColorGc));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x757a9b8c7d6e5f40ULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    uint64_t h = run_gc_round(gc, 0x75700001ULL + (uint64_t)r * 0x9e3779b9ULL);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0378_tricolor_mark_sweep checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(gc);
  return 0;
}
