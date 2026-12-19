#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 D16 (`b0386_hazard_ptr_reclaim`): Michael's hazard-pointer safe memory reclaimer. */

enum {
  N_THREADS = 16,
  HP_PER_THREAD = 2,
  TOTAL_HPS = 32,
  RETIRE_CAP = 96,
  RETIRE_THRESH = 48,
  MAX_NODES = 4096,
  OPS_PER_ROUND = 32000,
  ROUNDS = 45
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
  uint32_t hp_slots[TOTAL_HPS];
  uint32_t retire_lists[N_THREADS * RETIRE_CAP];
  size_t retire_len[N_THREADS];
  uint32_t snap[TOTAL_HPS];
  uint32_t free_pool[MAX_NODES];
  size_t free_top;
  uint32_t node_gen[MAX_NODES];
  uint32_t live_table[512];
  uint64_t reclaimed;
  uint64_t deferred;
  uint64_t scans;
  uint64_t reclaim_hash;
} HazardDomain;

static inline uint32_t hp_alloc_node(HazardDomain *restrict d) {
  if (d->free_top == 0) return NIL;
  uint32_t id = d->free_pool[--d->free_top];
  d->node_gen[id]++;
  return id;
}

static void hp_reset(HazardDomain *restrict d) {
  for (size_t i = 0; i < TOTAL_HPS; i++) d->hp_slots[i] = NIL;
  for (size_t t = 0; t < N_THREADS; t++) d->retire_len[t] = 0;
  d->free_top = MAX_NODES;
  for (size_t i = 0; i < MAX_NODES; i++) {
    d->free_pool[i] = (uint32_t)(MAX_NODES - 1 - i);
    d->node_gen[i] = 0;
  }
  for (size_t i = 0; i < 512; i++) d->live_table[i] = hp_alloc_node(d);
  d->reclaimed = 0;
  d->deferred = 0;
  d->scans = 0;
  d->reclaim_hash = 0xcbf29ce484222325ULL;
}

static void hp_sort_snap(uint32_t *restrict snap, size_t n) {
  for (size_t i = 1; i < n; i++) {
    uint32_t key = snap[i];
    size_t j = i;
    while (j > 0 && snap[j - 1] > key) {
      snap[j] = snap[j - 1];
      j--;
    }
    snap[j] = key;
  }
}

static inline bool hp_is_protected(const uint32_t *restrict snap, size_t n, uint32_t ptr) {
  size_t lo = 0, hi = n;
  while (lo < hi) {
    size_t mid = lo + ((hi - lo) >> 1);
    uint32_t v = snap[mid];
    if (v == ptr) return true;
    if (v < ptr) lo = mid + 1;
    else hi = mid;
  }
  return false;
}

static void hp_scan_retire(HazardDomain *restrict d, size_t tid) {
  d->scans++;
  size_t n_hp = 0;
  for (size_t i = 0; i < TOTAL_HPS; i++) {
    if (d->hp_slots[i] != NIL) d->snap[n_hp++] = d->hp_slots[i];
  }
  hp_sort_snap(d->snap, n_hp);
  size_t base = tid * RETIRE_CAP;
  size_t len = d->retire_len[tid];
  size_t kept = 0;
  for (size_t i = 0; i < len; i++) {
    uint32_t ptr = d->retire_lists[base + i];
    if (hp_is_protected(d->snap, n_hp, ptr)) {
      d->retire_lists[base + kept++] = ptr;
      d->deferred++;
    } else {
      uint32_t gen = d->node_gen[ptr];
      d->reclaim_hash = (d->reclaim_hash ^ ((uint64_t)ptr + ((uint64_t)gen << 16))) * 0x100000001b3ULL;
      d->free_pool[d->free_top++] = ptr;
      d->reclaimed++;
    }
  }
  d->retire_len[tid] = kept;
}

static inline void hp_retire(HazardDomain *restrict d, size_t tid, uint32_t ptr) {
  if (ptr == NIL) return;
  size_t len = d->retire_len[tid];
  if (len < RETIRE_CAP) {
    d->retire_lists[tid * RETIRE_CAP + len] = ptr;
    d->retire_len[tid] = len + 1;
  }
  if (d->retire_len[tid] >= RETIRE_THRESH) hp_scan_retire(d, tid);
}

static uint64_t run_hp_round(HazardDomain *restrict dom, uint64_t seed) {
  hp_reset(dom);
  uint64_t rng = seed;
  for (size_t step = 0; step < OPS_PER_ROUND; step++) {
    rng = splitmix64(rng);
    size_t tid = (size_t)rng & (N_THREADS - 1);
    uint64_t op = (rng >> 5) & 7ULL;
    size_t bucket = (size_t)(rng >> 10) & 511U;
    if (op < 4ULL) {
      size_t slot = (size_t)(rng >> 8) & 1U;
      dom->hp_slots[tid * HP_PER_THREAD + slot] = dom->live_table[bucket];
    } else if (op == 4ULL) {
      size_t slot = (size_t)(rng >> 8) & 1U;
      dom->hp_slots[tid * HP_PER_THREAD + slot] = NIL;
    } else {
      uint32_t fresh = hp_alloc_node(dom);
      if (fresh != NIL) {
        uint32_t old = dom->live_table[bucket];
        dom->live_table[bucket] = fresh;
        hp_retire(dom, tid, old);
      } else {
        hp_scan_retire(dom, tid);
      }
    }
  }
  for (size_t i = 0; i < TOTAL_HPS; i++) dom->hp_slots[i] = NIL;
  for (size_t t = 0; t < N_THREADS; t++) hp_scan_retire(dom, t);
  uint64_t still_retired = 0;
  for (size_t t = 0; t < N_THREADS; t++) still_retired += (uint64_t)dom->retire_len[t];
  return dom->reclaim_hash ^ dom->reclaimed ^ (dom->deferred << 18) ^ (dom->scans << 38) ^ still_retired;
}

int main(void) {
  HazardDomain *dom = (HazardDomain *)calloc(1, sizeof(HazardDomain));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x7729876543210fedULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    uint64_t h = run_hp_round(dom, 0x77200001ULL + (uint64_t)r * 0x9e3779b9ULL);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0386_hazard_ptr_reclaim checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(dom);
  return 0;
}
