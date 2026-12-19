#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { MEM_WORDS = 32768, N_BINS = 12, N_SLOTS = 512 };
static const uint32_t NIL = 0xffffffffU;
static const uint64_t ALLOC_BIT = 1ULL;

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

static inline size_t bin_for(size_t words) {
  size_t b = 0, cap = 4;
  while (b + 1 < N_BINS && words > cap) { cap <<= 1; b++; }
  return b;
}

typedef struct {
  uint64_t mem[MEM_WORDS];
  uint32_t bins[N_BINS], slots[N_SLOTS], slot_sz[N_SLOTS];
  size_t bump_top;
  uint64_t n_allocs, n_frees, n_coalesce, n_splits;
} LinearArena;

static inline void write_tags(LinearArena *restrict a, size_t hdr, size_t sz, uint64_t flag) {
  uint64_t tag = ((uint64_t)sz << 1) | flag;
  a->mem[hdr] = tag;
  a->mem[hdr + sz - 1] = tag;
}

static inline void list_push(LinearArena *restrict a, size_t hdr, size_t sz) {
  size_t b = bin_for(sz);
  uint32_t head = a->bins[b];
  a->mem[hdr + 1] = NIL;
  a->mem[hdr + 2] = head;
  if (head != NIL) a->mem[head + 1] = hdr;
  a->bins[b] = (uint32_t)hdr;
}

static inline void list_remove(LinearArena *restrict a, size_t hdr, size_t sz) {
  size_t b = bin_for(sz);
  uint32_t prev = (uint32_t)a->mem[hdr + 1], next = (uint32_t)a->mem[hdr + 2];
  if (prev != NIL) a->mem[prev + 2] = next; else a->bins[b] = next;
  if (next != NIL) a->mem[next + 1] = prev;
}

static uint32_t arena_alloc(LinearArena *restrict a, size_t req) {
  size_t need = req + 2 < 4 ? 4 : req + 2;
  for (size_t b = bin_for(need); b < N_BINS; b++) {
    uint32_t cur = a->bins[b];
    for (size_t p = 0; p < 8 && cur != NIL; p++) {
      size_t sz = (size_t)(a->mem[cur] >> 1);
      if (sz >= need) {
        list_remove(a, cur, sz);
        if (sz >= need + 4) {
          write_tags(a, cur, need, ALLOC_BIT);
          write_tags(a, cur + need, sz - need, 0);
          list_push(a, cur + need, sz - need);
          a->n_splits++;
        } else {
          write_tags(a, cur, sz, ALLOC_BIT);
        }
        a->n_allocs++;
        return cur;
      }
      cur = (uint32_t)a->mem[cur + 2];
    }
  }
  if (a->bump_top + need + 1 >= MEM_WORDS) return NIL;
  size_t h = a->bump_top;
  a->bump_top = h + need;
  write_tags(a, h, need, ALLOC_BIT);
  a->n_allocs++;
  return (uint32_t)h;
}

static void arena_free(LinearArena *restrict a, uint32_t hdr0) {
  if (hdr0 == NIL) return;
  size_t hdr = hdr0, sz = (size_t)(a->mem[hdr] >> 1);
  a->n_frees++;
  uint64_t pf = a->mem[hdr - 1];
  if (!(pf & ALLOC_BIT)) {
    size_t psz = (size_t)(pf >> 1);
    if (psz >= 4 && hdr > psz) {
      size_t ph = hdr - psz;
      list_remove(a, ph, psz);
      hdr = ph; sz += psz; a->n_coalesce++;
    }
  }
  size_t nh = hdr + sz;
  if (nh < a->bump_top && !(a->mem[nh] & ALLOC_BIT)) {
    size_t nsz = (size_t)(a->mem[nh] >> 1);
    if (nsz >= 4) { list_remove(a, nh, nsz); sz += nsz; a->n_coalesce++; }
  }
  if (hdr + sz == a->bump_top) { a->bump_top = hdr; return; }
  write_tags(a, hdr, sz, 0);
  list_push(a, hdr, sz);
}

static uint64_t arena_run(LinearArena *restrict a, uint64_t seed0) {
  a->mem[0] = (1ULL << 1) | ALLOC_BIT;
  a->bump_top = 1;
  for (size_t b = 0; b < N_BINS; b++) a->bins[b] = NIL;
  for (size_t s = 0; s < N_SLOTS; s++) { a->slots[s] = NIL; a->slot_sz[s] = 0; }
  a->n_allocs = 0; a->n_frees = 0; a->n_coalesce = 0; a->n_splits = 0;
  uint64_t rng = seed0, ph = 0xcbf29ce484222325ULL;
  for (size_t step = 0; step < 80000; step++) {
    rng = splitmix64(rng);
    size_t slot = (size_t)(rng & 511ULL);
    if (a->slots[slot] != NIL && (rng & 3ULL) != 0ULL) {
      ph = (ph ^ a->mem[a->slots[slot] + 1]) * 0x100000001b3ULL;
      arena_free(a, a->slots[slot]);
      a->slots[slot] = NIL; a->slot_sz[slot] = 0;
    } else {
      if (a->slots[slot] != NIL) { arena_free(a, a->slots[slot]); a->slots[slot] = NIL; }
      size_t req = ((rng & 15ULL) == 0ULL) ? (32 + ((size_t)(rng >> 12) & 255U)) : (2 + ((size_t)(rng >> 12) & 31U));
      uint32_t ptr = arena_alloc(a, req);
      if (ptr != NIL) { a->slots[slot] = ptr; a->slot_sz[slot] = (uint32_t)req; a->mem[ptr + 1] = rng; }
    }
  }
  uint64_t live = 0;
  for (size_t s = 0; s < N_SLOTS; s++) if (a->slots[s] != NIL) live++;
  return ph ^ (a->n_allocs * 0x9e3779b97f4a7c15ULL) ^ (a->n_coalesce * 31ULL) ^ (a->n_splits << 12) ^ ((uint64_t)a->bump_top << 24) ^ live;
}

int main(void) {
  LinearArena *arena = (LinearArena *)calloc(1, sizeof(LinearArena));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x517cc1b727220a95ULL;
  for (size_t round = 0; round < 8; round++) {
    uint64_t h = arena_run(arena, 0x299a4e0a00000299ULL + (uint64_t)round * 0x9e3779b97f4a7c15ULL);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0148_linear_mem_arena checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(arena);
  return 0;
}
