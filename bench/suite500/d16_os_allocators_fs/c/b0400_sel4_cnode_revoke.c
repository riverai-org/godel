#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 D16 (`b0400_sel4_cnode_revoke`): `seL4` CNode capability derivation tree (CDT) revoke. */

enum {
  MAX_SLOTS = 2048,
  OPS_PER_ROUND = 16000,
  ROUNDS = 88,
  CAP_NULL = 0,
  CAP_UNTYPED = 1,
  CAP_ENDPOINT = 2,
  CAP_FRAME = 3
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
  uint8_t kind;
  uint32_t obj_id;
  uint32_t badge;
  uint8_t rights;
  uint16_t depth;
  uint32_t mdb_prev;
  uint32_t mdb_next;
} CteSlot;

typedef struct {
  CteSlot slots[MAX_SLOTS];
  uint32_t free_stack[MAX_SLOTS];
  size_t free_top;
  uint64_t mints, copies, deletes, revokes, revoked_caps;
} Sel4CSpace;

static void cs_reset(Sel4CSpace *restrict c) {
  for (size_t i = 0; i < MAX_SLOTS; i++) {
    c->slots[i] = (CteSlot){CAP_NULL, 0, 0, 0, 0, NIL, NIL};
    c->free_stack[i] = (uint32_t)(MAX_SLOTS - 1 - i);
  }
  c->free_top = MAX_SLOTS;
  c->mints = 0;
  c->copies = 0;
  c->deletes = 0;
  c->revokes = 0;
  c->revoked_caps = 0;
}

static inline uint32_t cs_alloc(Sel4CSpace *restrict c) {
  return (c->free_top == 0) ? NIL : c->free_stack[--c->free_top];
}

static uint32_t cs_create_root(Sel4CSpace *restrict c, uint8_t kind, uint32_t obj_id) {
  uint32_t id = cs_alloc(c);
  if (id == NIL) return NIL;
  c->slots[id] = (CteSlot){kind, obj_id, 0, 0x0f, 0, NIL, NIL};
  return id;
}

static inline void cs_mdb_insert_after(Sel4CSpace *restrict c, uint32_t parent, uint32_t child) {
  uint32_t nxt = c->slots[parent].mdb_next;
  c->slots[child].mdb_prev = parent;
  c->slots[child].mdb_next = nxt;
  c->slots[parent].mdb_next = child;
  if (nxt != NIL) c->slots[nxt].mdb_prev = child;
}

static inline void cs_mdb_unlink(Sel4CSpace *restrict c, uint32_t slot) {
  uint32_t p = c->slots[slot].mdb_prev;
  uint32_t n = c->slots[slot].mdb_next;
  if (p != NIL) c->slots[p].mdb_next = n;
  if (n != NIL) c->slots[n].mdb_prev = p;
  c->slots[slot].mdb_prev = NIL;
  c->slots[slot].mdb_next = NIL;
}

static uint32_t cs_mint(Sel4CSpace *restrict c, uint32_t src, uint8_t rmask, uint32_t badge) {
  if (src == NIL || c->slots[src].kind == CAP_NULL) return NIL;
  uint32_t dst = cs_alloc(c);
  if (dst == NIL) return NIL;
  CteSlot s = c->slots[src];
  uint32_t nb = (s.badge != 0) ? s.badge : badge;
  c->slots[dst] = (CteSlot){s.kind, s.obj_id, nb, (uint8_t)(s.rights & rmask),
                            (uint16_t)(s.depth + 1U), NIL, NIL};
  cs_mdb_insert_after(c, src, dst);
  c->mints++;
  return dst;
}

static uint32_t cs_copy(Sel4CSpace *restrict c, uint32_t src, uint8_t rmask) {
  if (src == NIL || c->slots[src].kind == CAP_NULL) return NIL;
  uint32_t dst = cs_alloc(c);
  if (dst == NIL) return NIL;
  CteSlot s = c->slots[src];
  c->slots[dst] = (CteSlot){s.kind, s.obj_id, s.badge, (uint8_t)(s.rights & rmask), s.depth, NIL, NIL};
  cs_mdb_insert_after(c, src, dst);
  c->copies++;
  return dst;
}

static inline void cs_delete(Sel4CSpace *restrict c, uint32_t slot) {
  if (slot == NIL || c->slots[slot].kind == CAP_NULL) return;
  cs_mdb_unlink(c, slot);
  c->slots[slot].kind = CAP_NULL;
  c->slots[slot].depth = 0;
  c->free_stack[c->free_top++] = slot;
  c->deletes++;
}

static uint64_t cs_revoke(Sel4CSpace *restrict c, uint32_t slot) {
  if (slot == NIL || c->slots[slot].kind == CAP_NULL) return 0;
  c->revokes++;
  uint16_t base_depth = c->slots[slot].depth;
  uint64_t removed = 0;
  for (;;) {
    uint32_t nxt = c->slots[slot].mdb_next;
    if (nxt == NIL || c->slots[nxt].depth <= base_depth) break;
    cs_delete(c, nxt);
    removed++;
    c->revoked_caps++;
  }
  return removed;
}

static uint64_t run_sel4_round(Sel4CSpace *restrict cs, uint32_t *restrict roots, uint64_t seed) {
  cs_reset(cs);
  uint64_t rng = seed;
  for (size_t i = 0; i < 32; i++) {
    uint8_t k = (i % 3 == 0) ? CAP_UNTYPED : (i % 3 == 1) ? CAP_ENDPOINT : CAP_FRAME;
    roots[i] = cs_create_root(cs, k, (uint32_t)(i + 1));
  }
  uint32_t active[256];
  for (size_t i = 0; i < 256; i++) active[i] = (i < 32) ? roots[i] : NIL;
  uint64_t hash = 0xcbf29ce484222325ULL;
  for (size_t step = 0; step < OPS_PER_ROUND; step++) {
    rng = splitmix64(rng);
    uint64_t op = rng & 15ULL;
    size_t s1 = (size_t)(rng >> 4) & 255U;
    size_t s2 = (size_t)(rng >> 12) & 255U;
    if (op < 7ULL) {
      uint32_t src = (active[s1] != NIL && cs->slots[active[s1]].kind != CAP_NULL)
                         ? active[s1] : roots[s1 & 31U];
      uint8_t mask = (uint8_t)(((uint8_t)(rng >> 20) & 15U) | 1U);
      uint32_t badge = (uint32_t)(rng >> 24) & 0xffffU;
      uint32_t child = cs_mint(cs, src, mask, badge);
      if (child != NIL) {
        active[s2] = child;
        hash = (hash ^ ((uint64_t)child + ((uint64_t)cs->slots[child].depth << 16))) * 0x100000001b3ULL;
      }
    } else if (op < 11ULL) {
      uint32_t src = (active[s1] != NIL && cs->slots[active[s1]].kind != CAP_NULL)
                         ? active[s1] : roots[s1 & 31U];
      uint32_t child = cs_copy(cs, src, 0x0f);
      if (child != NIL) active[s2] = child;
    } else if (op < 13ULL) {
      if (s1 >= 32 && active[s1] != NIL) {
        cs_delete(cs, active[s1]);
        active[s1] = NIL;
      }
    } else {
      uint32_t target = (op == 15ULL) ? roots[s1 & 31U] : active[s1];
      uint64_t rev = cs_revoke(cs, target);
      hash = (hash ^ (rev + ((uint64_t)step << 8))) * 0x100000001b3ULL;
    }
  }
  for (size_t i = 0; i < 32; i++) (void)cs_revoke(cs, roots[i]);
  uint64_t live = 0;
  for (size_t i = 0; i < MAX_SLOTS; i++) {
    if (cs->slots[i].kind != CAP_NULL) live++;
  }
  return hash ^ cs->mints ^ (cs->copies << 14) ^ (cs->revoked_caps << 28) ^ (cs->revokes << 44) ^ live;
}

int main(void) {
  Sel4CSpace *cs = (Sel4CSpace *)calloc(1, sizeof(Sel4CSpace));
  uint32_t roots[32];
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x8000123456789abcULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    uint64_t h = run_sel4_round(cs, roots, 0x80000001ULL + (uint64_t)r * 0x9e3779b9ULL);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0400_sel4_cnode_revoke checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(cs);
  return 0;
}
