#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 D16 (`b0381_hashed_pt_hugepage`): Hashed page table and hugepage coalescer. */

enum {
  NUM_PTEGS = 1024,
  PTEG_WAYS = 8,
  HUGE_PAGES = 64,
  SUBPAGES_PER_HUGE = 64,
  ROUNDS = 24
};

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
  uint64_t tag;
  uint32_t pfn;
  uint8_t is_huge;
  uint8_t valid;
  uint8_t secondary;
} Hpte;

typedef struct {
  Hpte ptegs[NUM_PTEGS * PTEG_WAYS];
  uint64_t huge_mask[HUGE_PAGES];
  uint8_t huge_promoted[HUGE_PAGES];
  uint64_t promotions;
  uint64_t demotions;
  uint64_t evictions;
  uint64_t lookups;
  uint64_t hits;
} HashedPt;

static void hpt_reset(HashedPt *restrict pt) {
  for (size_t i = 0; i < NUM_PTEGS * PTEG_WAYS; i++) pt->ptegs[i].valid = 0;
  for (size_t i = 0; i < HUGE_PAGES; i++) {
    pt->huge_mask[i] = 0;
    pt->huge_promoted[i] = 0;
  }
  pt->promotions = 0;
  pt->demotions = 0;
  pt->evictions = 0;
  pt->lookups = 0;
  pt->hits = 0;
}

static inline size_t primary_hash(uint64_t vsid, uint64_t vpn) {
  return (size_t)((vsid * 0x9e3779b9ULL) ^ vpn ^ (vpn >> 10)) & (NUM_PTEGS - 1);
}

static inline uint64_t make_tag(uint64_t vsid, uint64_t vpn, uint8_t is_huge) {
  return (vsid << 36) | (vpn << 1) | (uint64_t)is_huge;
}

static void hpt_insert_raw(HashedPt *restrict pt, uint64_t vsid, uint64_t vpn, uint32_t pfn,
                           uint8_t is_huge) {
  size_t h1 = primary_hash(vsid, vpn);
  size_t h2 = h1 ^ (NUM_PTEGS - 1);
  uint64_t tag = make_tag(vsid, vpn, is_huge);
  size_t b1 = h1 * PTEG_WAYS;
  for (size_t w = 0; w < PTEG_WAYS; w++) {
    if (pt->ptegs[b1 + w].valid == 1 && pt->ptegs[b1 + w].tag == tag && pt->ptegs[b1 + w].secondary == 0) {
      pt->ptegs[b1 + w].pfn = pfn;
      return;
    }
  }
  for (size_t w = 0; w < PTEG_WAYS; w++) {
    if (pt->ptegs[b1 + w].valid == 0) {
      pt->ptegs[b1 + w] = (Hpte){tag, pfn, is_huge, 1, 0};
      return;
    }
  }
  size_t b2 = h2 * PTEG_WAYS;
  for (size_t w = 0; w < PTEG_WAYS; w++) {
    if (pt->ptegs[b2 + w].valid == 0) {
      pt->ptegs[b2 + w] = (Hpte){tag, pfn, is_huge, 1, 1};
      return;
    }
  }
  size_t vic = (size_t)vpn & (PTEG_WAYS - 1);
  pt->ptegs[b1 + vic] = (Hpte){tag, pfn, is_huge, 1, 0};
  pt->evictions++;
}

static void hpt_remove_raw(HashedPt *restrict pt, uint64_t vsid, uint64_t vpn, uint8_t is_huge) {
  size_t h1 = primary_hash(vsid, vpn);
  size_t h2 = h1 ^ (NUM_PTEGS - 1);
  uint64_t tag = make_tag(vsid, vpn, is_huge);
  size_t b1 = h1 * PTEG_WAYS;
  for (size_t w = 0; w < PTEG_WAYS; w++) {
    if (pt->ptegs[b1 + w].valid == 1 && pt->ptegs[b1 + w].tag == tag && pt->ptegs[b1 + w].secondary == 0) {
      pt->ptegs[b1 + w].valid = 0;
      return;
    }
  }
  size_t b2 = h2 * PTEG_WAYS;
  for (size_t w = 0; w < PTEG_WAYS; w++) {
    if (pt->ptegs[b2 + w].valid == 1 && pt->ptegs[b2 + w].tag == tag && pt->ptegs[b2 + w].secondary == 1) {
      pt->ptegs[b2 + w].valid = 0;
      return;
    }
  }
}

static inline uint64_t hpt_lookup_raw(const HashedPt *restrict pt, uint64_t vsid, uint64_t vpn,
                                      uint8_t is_huge) {
  size_t h1 = primary_hash(vsid, vpn);
  size_t h2 = h1 ^ (NUM_PTEGS - 1);
  uint64_t tag = make_tag(vsid, vpn, is_huge);
  size_t b1 = h1 * PTEG_WAYS;
  for (size_t w = 0; w < PTEG_WAYS; w++) {
    Hpte e = pt->ptegs[b1 + w];
    if (e.valid == 1 && e.tag == tag && e.secondary == 0) return (uint64_t)e.pfn + 1ULL;
  }
  size_t b2 = h2 * PTEG_WAYS;
  for (size_t w = 0; w < PTEG_WAYS; w++) {
    Hpte e = pt->ptegs[b2 + w];
    if (e.valid == 1 && e.tag == tag && e.secondary == 1) return (uint64_t)e.pfn + 1ULL;
  }
  return 0;
}

static void hpt_map_4k(HashedPt *restrict pt, uint64_t vsid, uint64_t vpn) {
  size_t hidx = (size_t)(vpn >> 6) & (HUGE_PAGES - 1);
  uint64_t sub = vpn & 63ULL;
  pt->huge_mask[hidx] |= (1ULL << sub);
  if (pt->huge_promoted[hidx] == 0) {
    hpt_insert_raw(pt, vsid, vpn, (uint32_t)((vsid << 12) + vpn), 0);
  }
}

static void hpt_unmap_4k(HashedPt *restrict pt, uint64_t vsid, uint64_t vpn) {
  size_t hidx = (size_t)(vpn >> 6) & (HUGE_PAGES - 1);
  uint64_t sub = vpn & 63ULL;
  uint64_t hbase = vpn & ~63ULL;
  if (pt->huge_promoted[hidx] == 1) {
    hpt_remove_raw(pt, vsid, hbase, 1);
    pt->huge_promoted[hidx] = 0;
    pt->demotions++;
    uint64_t mask = pt->huge_mask[hidx] & ~(1ULL << sub);
    pt->huge_mask[hidx] = mask;
    for (size_t s = 0; s < SUBPAGES_PER_HUGE; s++) {
      if ((mask & (1ULL << s)) != 0ULL) {
        uint64_t sv = hbase + (uint64_t)s;
        hpt_insert_raw(pt, vsid, sv, (uint32_t)((vsid << 12) + sv), 0);
      }
    }
  } else {
    pt->huge_mask[hidx] &= ~(1ULL << sub);
    hpt_remove_raw(pt, vsid, vpn, 0);
  }
}

static void hpt_scan_coalesce(HashedPt *restrict pt, uint64_t vsid) {
  for (size_t hidx = 0; hidx < HUGE_PAGES; hidx++) {
    if (pt->huge_promoted[hidx] == 0 && (size_t)__builtin_popcountll(pt->huge_mask[hidx]) >= 56) {
      uint64_t hbase = (uint64_t)hidx << 6;
      for (size_t s = 0; s < SUBPAGES_PER_HUGE; s++) hpt_remove_raw(pt, vsid, hbase + (uint64_t)s, 0);
      pt->huge_mask[hidx] = 0xffffffffffffffffULL;
      pt->huge_promoted[hidx] = 1;
      hpt_insert_raw(pt, vsid, hbase, (uint32_t)((vsid << 12) + hbase), 1);
      pt->promotions++;
    }
  }
}

static uint64_t hpt_translate(HashedPt *restrict pt, uint64_t vsid, uint64_t vpn) {
  pt->lookups++;
  uint64_t hbase = vpn & ~63ULL;
  uint64_t hres = hpt_lookup_raw(pt, vsid, hbase, 1);
  if (hres != 0ULL) {
    pt->hits++;
    return (hres - 1ULL) + (vpn & 63ULL);
  }
  uint64_t res = hpt_lookup_raw(pt, vsid, vpn, 0);
  if (res != 0ULL) {
    pt->hits++;
    return res - 1ULL;
  }
  return 0;
}

static uint64_t run_hpt_round(HashedPt *restrict pt, uint64_t seed) {
  hpt_reset(pt);
  uint64_t rng = seed;
  uint64_t vsid = (seed & 15ULL) + 1ULL;
  uint64_t hash = 0xcbf29ce484222325ULL;
  for (size_t step = 0; step < 24000; step++) {
    rng = splitmix64(rng);
    uint64_t op = rng & 7ULL;
    uint64_t vpn = (rng >> 8) & 4095ULL;
    if (op < 3ULL) hpt_map_4k(pt, vsid, vpn);
    else if (op == 3ULL) hpt_unmap_4k(pt, vsid, vpn);
    else {
      uint64_t pfn = hpt_translate(pt, vsid, vpn);
      hash = (hash ^ pfn ^ (uint64_t)step) * 0x100000001b3ULL;
    }
    if ((step & 1023U) == 1023U) hpt_scan_coalesce(pt, vsid);
  }
  return hash ^ pt->hits ^ (pt->promotions << 20) ^ (pt->demotions << 32) ^ (pt->evictions << 44);
}

int main(void) {
  HashedPt *pt = (HashedPt *)calloc(1, sizeof(HashedPt));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x7621122334455667ULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    uint64_t h = run_hpt_round(pt, 0x76200001ULL + (uint64_t)r * 0x9e3779b9ULL);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0381_hashed_pt_hugepage checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(pt);
  return 0;
}
