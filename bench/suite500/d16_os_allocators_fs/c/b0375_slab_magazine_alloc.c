#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 D16 (`b0375_slab_magazine_alloc`): Slab + per-CPU magazine size-class allocator. */

enum {
  NUM_CLASSES = 8,
  NUM_CPUS = 4,
  MAG_CAP = 16,
  MAX_MAGS = 256,
  SLABS_PER_CLASS = 32,
  TOTAL_SLABS = 256,
  LIVE_SLOTS = 1024,
  OPS_PER_ROUND = 24000,
  ROUNDS = 80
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
  uint32_t mag_objs[MAX_MAGS * MAG_CAP];
  uint16_t mag_cnt[MAX_MAGS];
  uint32_t mag_next[MAX_MAGS];
  uint32_t cpu_loaded[NUM_CLASSES * NUM_CPUS];
  uint32_t cpu_prev[NUM_CLASSES * NUM_CPUS];
  uint32_t depot_full[NUM_CLASSES];
  uint32_t depot_empty[NUM_CLASSES];
  uint64_t slab_free_mask[TOTAL_SLABS];
  uint16_t slab_inuse[TOTAL_SLABS];
  uint64_t slab_allocs;
  uint64_t depot_swaps;
} SlabAlloc;

static void slab_reset(SlabAlloc *restrict s) {
  s->slab_allocs = 0;
  s->depot_swaps = 0;
  for (size_t i = 0; i < TOTAL_SLABS; i++) {
    s->slab_free_mask[i] = 0xffffffffffffffffULL;
    s->slab_inuse[i] = 0;
  }
  for (size_t i = 0; i < MAX_MAGS; i++) {
    s->mag_cnt[i] = 0;
    s->mag_next[i] = NIL;
  }
  size_t mid = 0;
  for (size_t c = 0; c < NUM_CLASSES; c++) {
    s->depot_full[c] = NIL;
    s->depot_empty[c] = NIL;
    for (size_t cpu = 0; cpu < NUM_CPUS; cpu++) {
      size_t slot = c * NUM_CPUS + cpu;
      s->cpu_loaded[slot] = (uint32_t)mid++;
      s->cpu_prev[slot] = (uint32_t)mid++;
    }
    for (size_t k = 0; k < 24; k++) {
      uint32_t m = (uint32_t)mid;
      s->mag_next[mid] = s->depot_empty[c];
      s->depot_empty[c] = m;
      mid++;
    }
  }
}

static uint32_t slab_alloc_one(SlabAlloc *restrict s, size_t cls) {
  size_t base = cls * SLABS_PER_CLASS;
  for (size_t i = 0; i < SLABS_PER_CLASS; i++) {
    size_t sid = base + i;
    uint64_t mask = s->slab_free_mask[sid];
    if (mask != 0ULL) {
      size_t bit = (size_t)__builtin_ctzll(mask);
      s->slab_free_mask[sid] = mask & ~(1ULL << bit);
      s->slab_inuse[sid]++;
      s->slab_allocs++;
      return ((uint32_t)sid << 6) | (uint32_t)bit;
    }
  }
  return NIL;
}

static inline void slab_free_one(SlabAlloc *restrict s, uint32_t obj) {
  size_t sid = (size_t)(obj >> 6);
  uint64_t bit = (uint64_t)(obj & 63U);
  s->slab_free_mask[sid] |= (1ULL << bit);
  if (s->slab_inuse[sid] > 0) s->slab_inuse[sid]--;
}

static uint32_t slab_alloc_obj(SlabAlloc *restrict s, size_t cls, size_t cpu) {
  size_t slot = cls * NUM_CPUS + cpu;
  size_t loaded = (size_t)s->cpu_loaded[slot];
  if (s->mag_cnt[loaded] > 0) {
    size_t n = (size_t)s->mag_cnt[loaded] - 1;
    s->mag_cnt[loaded] = (uint16_t)n;
    return s->mag_objs[loaded * MAG_CAP + n];
  }
  size_t prev = (size_t)s->cpu_prev[slot];
  if (s->mag_cnt[prev] > 0) {
    s->cpu_loaded[slot] = (uint32_t)prev;
    s->cpu_prev[slot] = (uint32_t)loaded;
    s->depot_swaps++;
    size_t n = (size_t)s->mag_cnt[prev] - 1;
    s->mag_cnt[prev] = (uint16_t)n;
    return s->mag_objs[prev * MAG_CAP + n];
  }
  uint32_t full = s->depot_full[cls];
  if (full != NIL) {
    s->depot_full[cls] = s->mag_next[full];
    s->mag_next[prev] = s->depot_empty[cls];
    s->depot_empty[cls] = (uint32_t)prev;
    s->cpu_prev[slot] = (uint32_t)loaded;
    s->cpu_loaded[slot] = full;
    s->depot_swaps++;
    size_t n = (size_t)s->mag_cnt[full] - 1;
    s->mag_cnt[full] = (uint16_t)n;
    return s->mag_objs[(size_t)full * MAG_CAP + n];
  }
  return slab_alloc_one(s, cls);
}

static void slab_free_obj(SlabAlloc *restrict s, size_t cls, size_t cpu, uint32_t obj) {
  size_t slot = cls * NUM_CPUS + cpu;
  size_t loaded = (size_t)s->cpu_loaded[slot];
  if (s->mag_cnt[loaded] < MAG_CAP) {
    size_t n = (size_t)s->mag_cnt[loaded];
    s->mag_objs[loaded * MAG_CAP + n] = obj;
    s->mag_cnt[loaded] = (uint16_t)(n + 1);
    return;
  }
  size_t prev = (size_t)s->cpu_prev[slot];
  if (s->mag_cnt[prev] < MAG_CAP) {
    s->cpu_loaded[slot] = (uint32_t)prev;
    s->cpu_prev[slot] = (uint32_t)loaded;
    s->depot_swaps++;
    size_t n = (size_t)s->mag_cnt[prev];
    s->mag_objs[prev * MAG_CAP + n] = obj;
    s->mag_cnt[prev] = (uint16_t)(n + 1);
    return;
  }
  uint32_t empty = s->depot_empty[cls];
  if (empty != NIL) {
    s->depot_empty[cls] = s->mag_next[empty];
    s->mag_next[prev] = s->depot_full[cls];
    s->depot_full[cls] = (uint32_t)prev;
    s->cpu_prev[slot] = (uint32_t)loaded;
    s->cpu_loaded[slot] = empty;
    s->depot_swaps++;
    s->mag_objs[(size_t)empty * MAG_CAP] = obj;
    s->mag_cnt[empty] = 1;
    return;
  }
  slab_free_one(s, obj);
}

static uint64_t slab_reap_depot(SlabAlloc *restrict s) {
  uint64_t reclaimed = 0;
  for (size_t c = 0; c < NUM_CLASSES; c++) {
    uint32_t m = s->depot_full[c];
    s->depot_full[c] = NIL;
    while (m != NIL) {
      uint32_t nxt = s->mag_next[m];
      size_t cnt = (size_t)s->mag_cnt[m];
      for (size_t i = 0; i < cnt; i++) {
        slab_free_one(s, s->mag_objs[(size_t)m * MAG_CAP + i]);
        reclaimed++;
      }
      s->mag_cnt[m] = 0;
      s->mag_next[m] = s->depot_empty[c];
      s->depot_empty[c] = m;
      m = nxt;
    }
  }
  return reclaimed;
}

static uint64_t run_slab_round(SlabAlloc *restrict s, uint32_t *restrict live_obj,
                               uint8_t *restrict live_cls, uint64_t seed) {
  slab_reset(s);
  for (size_t i = 0; i < LIVE_SLOTS; i++) {
    live_obj[i] = NIL;
    live_cls[i] = 0;
  }
  uint64_t rng = seed;
  uint64_t hash = 0xcbf29ce484222325ULL;
  for (size_t step = 0; step < OPS_PER_ROUND; step++) {
    rng = splitmix64(rng);
    size_t slot = (size_t)rng & (LIVE_SLOTS - 1);
    size_t cpu = (size_t)(rng >> 10) & (NUM_CPUS - 1);
    uint32_t cur = live_obj[slot];
    if (cur != NIL && ((rng >> 12) & 3ULL) != 0ULL) {
      slab_free_obj(s, (size_t)live_cls[slot], cpu, cur);
      live_obj[slot] = NIL;
      hash = (hash ^ ((uint64_t)cur + (uint64_t)cpu)) * 0x100000001b3ULL;
    } else {
      if (cur != NIL) {
        slab_free_obj(s, (size_t)live_cls[slot], cpu, cur);
        live_obj[slot] = NIL;
      }
      size_t cls = (size_t)(rng >> 16) & (NUM_CLASSES - 1);
      uint32_t obj = slab_alloc_obj(s, cls, cpu);
      live_obj[slot] = obj;
      live_cls[slot] = (uint8_t)cls;
      hash = (hash ^ ((uint64_t)obj ^ ((uint64_t)cls << 20))) * 0x100000001b3ULL;
    }
    if ((step & 4095U) == 4095U) {
      uint64_t rec = slab_reap_depot(s);
      hash = (hash ^ rec) * 0x100000001b3ULL;
    }
  }
  return hash ^ s->slab_allocs ^ (s->depot_swaps << 16);
}

int main(void) {
  SlabAlloc *slab = (SlabAlloc *)calloc(1, sizeof(SlabAlloc));
  uint32_t *live_obj = (uint32_t *)malloc(LIVE_SLOTS * sizeof(uint32_t));
  uint8_t *live_cls = (uint8_t *)malloc(LIVE_SLOTS * sizeof(uint8_t));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x9e3779b97f4a7c15ULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    uint64_t h = run_slab_round(slab, live_obj, live_cls, 0x753c0001ULL + (uint64_t)r * 0xbf58476dULL);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0375_slab_magazine_alloc checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(live_cls);
  free(live_obj);
  free(slab);
  return 0;
}
