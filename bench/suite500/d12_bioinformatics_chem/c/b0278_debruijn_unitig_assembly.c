#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
  KMER_K = 11,
  KM1_MASK = 0xfffffu,
  KMER_MASK = 0x3fffffu,
  HT_SIZE = 65536,
  HT_MASK = 65535,
  EMPTY_KEY = 0xffffffffu,
  TIP_MAX_LEN = 16,
  MIN_SOLID_COV = 3
};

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

static inline size_t hash_kmer(uint32_t x) {
  x = ((x >> 16) ^ x) * 0x45d9f3bu;
  x = ((x >> 16) ^ x) * 0x45d9f3bu;
  x = (x >> 16) ^ x;
  return (size_t)x & HT_MASK;
}

typedef struct {
  uint32_t key;
  uint16_t cov;
  uint8_t alive;
  uint8_t visited;
} KmerSlot;

static inline void ht_add(KmerSlot *restrict tbl, uint32_t kmer) {
  size_t slot = hash_kmer(kmer);
  for (size_t p = 0; p < HT_SIZE; p++) {
    uint32_t cur = tbl[slot].key;
    if (cur == EMPTY_KEY) {
      tbl[slot] = (KmerSlot){kmer, 1u, 1u, 0u};
      return;
    }
    if (cur == kmer) {
      if (tbl[slot].cov < 65000u) tbl[slot].cov++;
      return;
    }
    slot = (slot + 1) & HT_MASK;
  }
}

static inline int32_t ht_find(const KmerSlot *restrict tbl, uint32_t kmer) {
  size_t slot = hash_kmer(kmer);
  for (size_t p = 0; p < HT_SIZE; p++) {
    uint32_t cur = tbl[slot].key;
    if (cur == EMPTY_KEY) return -1;
    if (cur == kmer) return (int32_t)slot;
    slot = (slot + 1) & HT_MASK;
  }
  return -1;
}

static inline size_t out_degree(const KmerSlot *restrict tbl, uint32_t kmer, uint32_t *only_next) {
  uint32_t prefix = (kmer & KM1_MASK) << 2;
  size_t deg = 0;
  uint32_t nxt = 0;
  for (uint32_t b = 0; b < 4; b++) {
    uint32_t cand = prefix | b;
    int32_t idx = ht_find(tbl, cand);
    if (idx >= 0 && tbl[idx].alive) {
      deg++;
      nxt = cand;
    }
  }
  *only_next = nxt;
  return deg;
}

static inline size_t in_degree(const KmerSlot *restrict tbl, uint32_t kmer, uint32_t *only_prev) {
  uint32_t suffix = kmer >> 2;
  size_t deg = 0;
  uint32_t prv = 0;
  for (uint32_t b = 0; b < 4; b++) {
    uint32_t cand = (b << 20) | suffix;
    int32_t idx = ht_find(tbl, cand);
    if (idx >= 0 && tbl[idx].alive) {
      deg++;
      prv = cand;
    }
  }
  *only_prev = prv;
  return deg;
}

static uint8_t *gen_reads(size_t genome_len, size_t num_reads, size_t read_len, uint64_t seed) {
  uint8_t *genome = (uint8_t *)malloc(genome_len);
  uint64_t rng = seed;
  for (size_t i = 0; i < genome_len; i++) {
    rng = splitmix64(rng);
    genome[i] = (uint8_t)(rng & 3ULL);
  }
  uint8_t *reads = (uint8_t *)malloc(num_reads * read_len);
  for (size_t r = 0; r < num_reads; r++) {
    rng = splitmix64(rng);
    size_t start = (size_t)(rng % (uint64_t)(genome_len - read_len));
    for (size_t j = 0; j < read_len; j++) {
      uint8_t b = genome[start + j];
      rng = splitmix64(rng);
      if ((rng & 255ULL) == 0) b = (uint8_t)((b + 1u) & 3u);
      reads[r * read_len + j] = b;
    }
  }
  free(genome);
  return reads;
}

static uint64_t assemble_unitigs(const uint8_t *restrict reads, size_t num_reads,
                                 size_t read_len, KmerSlot *restrict tbl) {
  for (size_t s = 0; s < HT_SIZE; s++) tbl[s] = (KmerSlot){EMPTY_KEY, 0u, 0u, 0u};
  for (size_t r = 0; r < num_reads; r++) {
    const uint8_t *rp = reads + r * read_len;
    uint32_t kmer = 0;
    for (size_t j = 0; j < read_len; j++) {
      kmer = ((kmer << 2) | rp[j]) & KMER_MASK;
      if (j + 1 >= KMER_K) ht_add(tbl, kmer);
    }
  }
  for (size_t s = 0; s < HT_SIZE; s++) {
    if (tbl[s].key != EMPTY_KEY && tbl[s].cov < 2u) tbl[s].alive = 0u;
  }

  uint64_t clipped = 0;
  for (size_t s = 0; s < HT_SIZE; s++) {
    if (tbl[s].key == EMPTY_KEY || !tbl[s].alive) continue;
    uint32_t k0 = tbl[s].key, dummy = 0;
    if (out_degree(tbl, k0, &dummy) == 0 && tbl[s].cov < MIN_SOLID_COV) {
      uint32_t cur = k0;
      for (size_t steps = 0; steps < TIP_MAX_LEN; steps++) {
        int32_t idx = ht_find(tbl, cur);
        if (idx < 0 || !tbl[idx].alive) break;
        uint32_t prev_k = 0;
        size_t od = out_degree(tbl, cur, &dummy);
        size_t id = in_degree(tbl, cur, &prev_k);
        if (od > 0 || tbl[idx].cov >= MIN_SOLID_COV) break;
        tbl[idx].alive = 0u;
        clipped++;
        if (id != 1) break;
        cur = prev_k;
      }
    }
  }

  uint64_t h = 0xcbf29ce484222325ULL ^ clipped;
  uint64_t total_unitigs = 0, total_bases = 0;
  for (size_t s = 0; s < HT_SIZE; s++) {
    if (tbl[s].key == EMPTY_KEY || !tbl[s].alive || tbl[s].visited) continue;
    uint32_t k0 = tbl[s].key, dummy = 0;
    if (in_degree(tbl, k0, &dummy) == 1 && out_degree(tbl, k0, &dummy) == 1) continue;
    tbl[s].visited = 1u;
    uint32_t prefix = (k0 & KM1_MASK) << 2;
    for (uint32_t b = 0; b < 4; b++) {
      uint32_t next0 = prefix | b;
      int32_t idx0 = ht_find(tbl, next0);
      if (idx0 < 0 || !tbl[idx0].alive || tbl[idx0].visited) continue;
      total_unitigs++;
      uint64_t ulen = KMER_K;
      uint64_t uh = k0;
      uint32_t cur = next0;
      for (size_t wl = 0; wl < 4096; wl++) {
        int32_t ci = ht_find(tbl, cur);
        if (ci < 0 || !tbl[ci].alive || tbl[ci].visited) break;
        tbl[ci].visited = 1u;
        ulen++;
        uh = (uh ^ (cur & 3u)) * 0x100000001b3ULL;
        uint32_t nxt = 0;
        size_t id = in_degree(tbl, cur, &dummy);
        size_t od = out_degree(tbl, cur, &nxt);
        if (id != 1 || od != 1) break;
        cur = nxt;
      }
      total_bases += ulen;
      h = (h ^ uh ^ (ulen << 17)) * 0x100000001b3ULL;
    }
  }
  return (h ^ total_unitigs ^ (total_bases << 24)) * 0x100000001b3ULL;
}

int main(void) {
  const size_t genome_len = 6000, num_reads = 1600, read_len = 80;
  uint8_t *reads = gen_reads(genome_len, num_reads, read_len, 0x0562d001ULL);
  KmerSlot *tbl = (KmerSlot *)malloc(HT_SIZE * sizeof(KmerSlot));

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t rep = 0; rep < 4; rep++) {
    uint64_t h = assemble_unitigs(reads, num_reads, read_len, tbl);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0278_debruijn_unitig_assembly checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(reads);
  free(tbl);
  return 0;
}
