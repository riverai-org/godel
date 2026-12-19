#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 D16 (`b0380_belady_opt_oracle`): Belady OPT furthest-next-use page replacement oracle. */

enum {
  TRACE_LEN = 65536,
  KEY_SPACE = 4096,
  CACHE_CAP = 256,
  ROUNDS = 10
};

static const uint32_t INF_POS = 0x7fffffffU;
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
  uint32_t next_use;
  uint32_t page;
} HeapItem;

typedef struct {
  HeapItem heap[CACHE_CAP + 1];
  uint32_t pos_in_heap[KEY_SPACE];
  size_t size;
} BeladyOracle;

static void oracle_reset(BeladyOracle *restrict o) {
  o->size = 0;
  for (size_t i = 0; i < KEY_SPACE; i++) o->pos_in_heap[i] = NIL;
}

static inline bool item_greater(HeapItem a, HeapItem b) {
  return (a.next_use > b.next_use) || (a.next_use == b.next_use && a.page > b.page);
}

static inline void oracle_swap(BeladyOracle *restrict o, size_t i, size_t j) {
  HeapItem a = o->heap[i];
  HeapItem b = o->heap[j];
  o->heap[i] = b;
  o->heap[j] = a;
  o->pos_in_heap[b.page] = (uint32_t)i;
  o->pos_in_heap[a.page] = (uint32_t)j;
}

static void oracle_sift_up(BeladyOracle *restrict o, size_t i) {
  while (i > 0) {
    size_t p = (i - 1) >> 1;
    if (item_greater(o->heap[i], o->heap[p])) {
      oracle_swap(o, i, p);
      i = p;
    } else {
      break;
    }
  }
}

static void oracle_sift_down(BeladyOracle *restrict o, size_t i) {
  for (;;) {
    size_t l = (i << 1) + 1;
    if (l >= o->size) break;
    size_t best = l;
    size_t r = l + 1;
    if (r < o->size && item_greater(o->heap[r], o->heap[l])) best = r;
    if (item_greater(o->heap[best], o->heap[i])) {
      oracle_swap(o, i, best);
      i = best;
    } else {
      break;
    }
  }
}

static inline void oracle_push(BeladyOracle *restrict o, uint32_t page, uint32_t next_use) {
  size_t idx = o->size++;
  o->heap[idx] = (HeapItem){next_use, page};
  o->pos_in_heap[page] = (uint32_t)idx;
  oracle_sift_up(o, idx);
}

static inline void oracle_update(BeladyOracle *restrict o, uint32_t page, uint32_t new_next) {
  size_t idx = o->pos_in_heap[page];
  uint32_t old = o->heap[idx].next_use;
  o->heap[idx].next_use = new_next;
  if (new_next > old) oracle_sift_up(o, idx);
  else oracle_sift_down(o, idx);
}

static inline uint32_t oracle_evict(BeladyOracle *restrict o) {
  uint32_t victim = o->heap[0].page;
  o->pos_in_heap[victim] = NIL;
  o->size--;
  if (o->size > 0) {
    HeapItem last = o->heap[o->size];
    o->heap[0] = last;
    o->pos_in_heap[last.page] = 0;
    oracle_sift_down(o, 0);
  }
  return victim;
}

static void gen_trace_and_next(uint32_t *restrict trace, uint32_t *restrict next_use,
                               uint32_t *restrict last_seen, uint64_t seed) {
  uint64_t rng = seed;
  uint32_t phase_base = 0;
  for (size_t i = 0; i < TRACE_LEN; i++) {
    if ((i & 4095U) == 0U) {
      rng = splitmix64(rng);
      phase_base = (uint32_t)(rng >> 8) & 3071U;
    }
    rng = splitmix64(rng);
    uint64_t r = rng & 15ULL;
    if (r < 10ULL) trace[i] = (phase_base + ((uint32_t)(rng >> 8) & 255U)) & 4095U;
    else if (r < 14ULL) trace[i] = (uint32_t)(rng >> 8) & 1023U;
    else trace[i] = (uint32_t)(rng >> 8) & 4095U;
  }
  for (size_t k = 0; k < KEY_SPACE; k++) last_seen[k] = INF_POS;
  for (size_t i = TRACE_LEN; i > 0; i--) {
    uint32_t k = trace[i - 1];
    next_use[i - 1] = last_seen[k];
    last_seen[k] = (uint32_t)(i - 1);
  }
}

static uint64_t run_belady(BeladyOracle *restrict o, const uint32_t *restrict trace,
                           const uint32_t *restrict next_use) {
  oracle_reset(o);
  uint64_t hits = 0, misses = 0;
  uint64_t ev_hash = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < TRACE_LEN; i++) {
    uint32_t p = trace[i];
    uint32_t nxt = next_use[i];
    if (o->pos_in_heap[p] != NIL) {
      hits++;
      oracle_update(o, p, nxt);
    } else {
      misses++;
      if (o->size >= CACHE_CAP) {
        uint32_t v = oracle_evict(o);
        ev_hash = (ev_hash ^ ((uint64_t)v + (uint64_t)i)) * 0x100000001b3ULL;
      }
      oracle_push(o, p, nxt);
    }
  }
  return ev_hash ^ (hits << 20) ^ misses;
}

int main(void) {
  uint32_t *trace = (uint32_t *)malloc(TRACE_LEN * sizeof(uint32_t));
  uint32_t *next_use = (uint32_t *)malloc(TRACE_LEN * sizeof(uint32_t));
  uint32_t *last_seen = (uint32_t *)malloc(KEY_SPACE * sizeof(uint32_t));
  BeladyOracle *oracle = (BeladyOracle *)calloc(1, sizeof(BeladyOracle));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x760123456789abcdULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    gen_trace_and_next(trace, next_use, last_seen, 0x76000001ULL + (uint64_t)r * 0x9e3779b9ULL);
    uint64_t h = run_belady(oracle, trace, next_use);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0380_belady_opt_oracle checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(oracle);
  free(last_seen);
  free(next_use);
  free(trace);
  return 0;
}
