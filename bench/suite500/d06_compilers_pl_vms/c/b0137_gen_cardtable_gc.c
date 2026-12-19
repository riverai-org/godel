#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { NURSERY_SZ = 1024, OLD_SZ = 4096, CARD_SHIFT = 4, N_CARDS = 256, N_ROOTS = 64 };
static const uint32_t NIL = 0xffffffffU;
static const uint32_t OLD_BIT = 0x80000000U;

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

typedef struct { uint8_t age, fwd_flag; uint32_t c0, c1, fwd; uint64_t val; } YoungObj;
typedef struct { uint8_t state; uint32_t c0, c1, next_free; uint64_t val; } OldObj;

typedef struct {
  YoungObj nurs_a[NURSERY_SZ], nurs_b[NURSERY_SZ];
  bool use_a;
  size_t nurs_top, old_live;
  OldObj old[OLD_SZ];
  uint32_t old_free, roots[N_ROOTS], mark_stk[OLD_SZ];
  uint8_t cards[N_CARDS];
  uint64_t minor_gcs, major_gcs, promotions, dirty_scans;
} GenGc;

static void gg_major(GenGc *restrict g) {
  size_t sp = 0;
  for (size_t r = 0; r < N_ROOTS; r++) {
    uint32_t p = g->roots[r];
    if (p != NIL && (p & OLD_BIT)) {
      uint32_t idx = p & ~OLD_BIT;
      if (g->old[idx].state == 1) { g->old[idx].state = 2; g->mark_stk[sp++] = idx; }
    }
  }
  const YoungObj *nurs = g->use_a ? g->nurs_a : g->nurs_b;
  for (size_t i = 0; i < g->nurs_top; i++) {
    uint32_t ps[2] = {nurs[i].c0, nurs[i].c1};
    for (size_t w = 0; w < 2; w++) {
      if (ps[w] != NIL && (ps[w] & OLD_BIT)) {
        uint32_t idx = ps[w] & ~OLD_BIT;
        if (g->old[idx].state == 1) { g->old[idx].state = 2; g->mark_stk[sp++] = idx; }
      }
    }
  }
  while (sp > 0) {
    uint32_t idx = g->mark_stk[--sp];
    uint32_t ch[2] = {g->old[idx].c0, g->old[idx].c1};
    for (size_t w = 0; w < 2; w++) {
      if (ch[w] != NIL && (ch[w] & OLD_BIT)) {
        uint32_t ci = ch[w] & ~OLD_BIT;
        if (g->old[ci].state == 1) { g->old[ci].state = 2; g->mark_stk[sp++] = ci; }
      }
    }
  }
  size_t live = 0;
  for (size_t i = 0; i < OLD_SZ; i++) {
    if (g->old[i].state == 1) {
      g->old[i].state = 0; g->old[i].c0 = NIL; g->old[i].c1 = NIL;
      g->old[i].next_free = g->old_free; g->old_free = (uint32_t)i;
    } else if (g->old[i].state == 2) { g->old[i].state = 1; live++; }
  }
  g->old_live = live;
  g->major_gcs++;
}

static inline uint32_t gg_alloc_old(GenGc *restrict g, uint32_t c0, uint32_t c1, uint64_t val) {
  if (g->old_free == NIL) { gg_major(g); if (g->old_free == NIL) return NIL; }
  uint32_t id = g->old_free;
  g->old_free = g->old[id].next_free;
  g->old[id] = (OldObj){1, c0, c1, NIL, val};
  g->old_live++;
  if ((c0 != NIL && !(c0 & OLD_BIT)) || (c1 != NIL && !(c1 & OLD_BIT))) g->cards[id >> CARD_SHIFT] = 1;
  return id | OLD_BIT;
}

static inline uint32_t gg_evac(GenGc *restrict g, uint32_t ptr, size_t *restrict to_top) {
  if (ptr == NIL || (ptr & OLD_BIT)) return ptr;
  YoungObj *from = g->use_a ? g->nurs_a : g->nurs_b;
  YoungObj *to = g->use_a ? g->nurs_b : g->nurs_a;
  YoungObj *obj = &from[ptr];
  if (obj->fwd_flag) return obj->fwd;
  if (obj->age >= 2 && g->old_free != NIL) {
    uint32_t op = gg_alloc_old(g, obj->c0, obj->c1, obj->val);
    obj->fwd_flag = 1; obj->fwd = op; g->promotions++;
    return op;
  }
  uint32_t dst = (uint32_t)(*to_top)++;
  to[dst] = (YoungObj){(uint8_t)(obj->age + 1), 0, obj->c0, obj->c1, NIL, obj->val};
  obj->fwd_flag = 1; obj->fwd = dst;
  return dst;
}

static void gg_minor(GenGc *restrict g) {
  size_t to_top = 0;
  for (size_t r = 0; r < N_ROOTS; r++) g->roots[r] = gg_evac(g, g->roots[r], &to_top);
  for (size_t card = 0; card < N_CARDS; card++) {
    if (!g->cards[card]) continue;
    g->cards[card] = 0;
    g->dirty_scans++;
    size_t base = card << CARD_SHIFT;
    bool sd = false;
    for (size_t off = 0; off < 16; off++) {
      size_t oi = base + off;
      if (g->old[oi].state != 1) continue;
      uint32_t e0 = gg_evac(g, g->old[oi].c0, &to_top);
      uint32_t e1 = gg_evac(g, g->old[oi].c1, &to_top);
      g->old[oi].c0 = e0; g->old[oi].c1 = e1;
      if ((e0 != NIL && !(e0 & OLD_BIT)) || (e1 != NIL && !(e1 & OLD_BIT))) sd = true;
    }
    if (sd) g->cards[card] = 1;
  }
  YoungObj *to = g->use_a ? g->nurs_b : g->nurs_a;
  for (size_t scan = 0; scan < to_top; scan++) {
    to[scan].c0 = gg_evac(g, to[scan].c0, &to_top);
    to[scan].c1 = gg_evac(g, to[scan].c1, &to_top);
  }
  g->use_a = !g->use_a;
  g->nurs_top = to_top;
  g->minor_gcs++;
  if (g->old_live >= 3200) gg_major(g);
}

static inline uint32_t gg_alloc_young(GenGc *restrict g, uint32_t c0, uint32_t c1, uint64_t val) {
  if (g->nurs_top >= NURSERY_SZ) {
    gg_minor(g);
    if (g->nurs_top >= NURSERY_SZ) return gg_alloc_old(g, c0, c1, val);
  }
  uint32_t id = (uint32_t)g->nurs_top++;
  YoungObj *sp = g->use_a ? g->nurs_a : g->nurs_b;
  sp[id] = (YoungObj){0, 0, c0, c1, NIL, val};
  return id;
}

static inline void gg_write(GenGc *restrict g, uint32_t holder, size_t slot, uint32_t val) {
  if (holder == NIL) return;
  if (holder & OLD_BIT) {
    uint32_t oi = holder & ~OLD_BIT;
    if (slot == 0) g->old[oi].c0 = val; else g->old[oi].c1 = val;
    if (val != NIL && !(val & OLD_BIT)) g->cards[oi >> CARD_SHIFT] = 1;
    return;
  }
  YoungObj *sp = g->use_a ? g->nurs_a : g->nurs_b;
  if (slot == 0) sp[holder].c0 = val; else sp[holder].c1 = val;
}

static uint64_t gg_run(GenGc *restrict g, uint64_t seed0) {
  g->use_a = true; g->nurs_top = 0; g->old_free = 0; g->old_live = 0;
  g->minor_gcs = 0; g->major_gcs = 0; g->promotions = 0; g->dirty_scans = 0;
  for (size_t i = 0; i < OLD_SZ; i++) g->old[i] = (OldObj){0, NIL, NIL, i + 1 < OLD_SZ ? (uint32_t)(i + 1) : NIL, 0};
  memset(g->cards, 0, sizeof(g->cards));
  for (size_t r = 0; r < N_ROOTS; r++) g->roots[r] = NIL;
  uint64_t rng = seed0;
  for (size_t r = 0; r < N_ROOTS; r++) { rng = splitmix64(rng); g->roots[r] = gg_alloc_young(g, NIL, NIL, rng); }
  for (size_t step = 0; step < 240000; step++) {
    rng = splitmix64(rng);
    size_t r0 = (size_t)(rng & 63ULL), r1 = (size_t)((rng >> 8) & 63ULL), r2 = (size_t)((rng >> 16) & 63ULL);
    uint32_t c0 = ((rng & 3ULL) == 0ULL) ? g->roots[r0] : NIL;
    uint32_t c1 = ((rng & 15ULL) == 0ULL) ? g->roots[r1] : NIL;
    uint32_t obj = gg_alloc_young(g, c0, c1, rng);
    if (obj != NIL) {
      if ((rng & 7ULL) == 0ULL) g->roots[r2] = obj;
      else if ((rng & 15ULL) == 1ULL) gg_write(g, g->roots[r2], (size_t)((rng >> 24) & 1ULL), obj);
    }
    if ((step & 15U) == 15U) g->roots[r0] = NIL;
  }
  uint64_t old_sum = 0;
  for (size_t i = 0; i < OLD_SZ; i++) if (g->old[i].state == 1) old_sum += g->old[i].val;
  return (g->minor_gcs * 0x9e3779b97f4a7c15ULL) ^ (g->major_gcs * 31ULL) ^ (g->promotions << 12) ^ (g->dirty_scans << 24) ^ old_sum;
}

int main(void) {
  GenGc *gc = (GenGc *)calloc(1, sizeof(GenGc));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 8; round++) {
    uint64_t h = gg_run(gc, 0x2869e00000000286ULL + (uint64_t)round * 0x517cc1b727220a95ULL);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0137_gen_cardtable_gc checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(gc);
  return 0;
}
