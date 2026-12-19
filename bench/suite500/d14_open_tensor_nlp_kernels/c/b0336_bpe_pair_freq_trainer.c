#define _POSIX_C_SOURCE 200809L
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { NWORDS = 640, MAX_WLEN = 24, MERGES = 128, HT_CAP = 4096, HT_MASK = 4095, ROUNDS = 3 };
static const uint64_t FNV_OFFSET = 14695981039346656037ULL;
static const uint64_t FNV_PRIME = 1099511628211ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

typedef struct {
  uint32_t left, right, new_id;
  uint64_t freq;
} MergeRule;

static void init_corpus(uint32_t *restrict syms, size_t *restrict wlen, uint64_t *restrict wfreq,
                        uint64_t seed) {
  static const uint8_t syllables[48] = {
      't','h','e','i','n','g','t','i','o','n','r','e',
      'a','n','d','e','s','t','p','r','o','c','o','n',
      'd','i','s','m','e','n','t','a','l','f','o','r',
      's','t','r','c','o','m','p','a','r','e','d','_',
  };
  uint64_t rng = seed;
  for (size_t w = 0; w < NWORDS; w++) {
    rng = splitmix64(rng);
    size_t nsyl = 3 + ((size_t)rng % 4);
    wlen[w] = nsyl * 3;
    wfreq[w] = 1 + ((rng >> 8) % 64ULL);
    uint32_t *dst = syms + w * MAX_WLEN;
    for (size_t s = 0; s < nsyl; s++) {
      rng = splitmix64(rng);
      size_t pick = ((size_t)rng % 16) * 3;
      dst[s * 3] = syllables[pick];
      dst[s * 3 + 1] = syllables[pick + 1];
      dst[s * 3 + 2] = syllables[pick + 2];
    }
  }
}

static inline void add_pair(uint64_t *restrict ht_key, uint64_t *restrict ht_val,
                            size_t *restrict used_slots, size_t *used_len,
                            uint32_t a, uint32_t b, uint64_t weight) {
  uint64_t key = ((((uint64_t)a) << 32) | (uint64_t)b) + 1ULL;
  size_t slot = (size_t)((key * 0x9e3779b97f4a7c15ULL) >> 52) & HT_MASK;
  for (size_t probe = 0; probe < HT_CAP; probe++) {
    uint64_t cur = ht_key[slot];
    if (cur == 0ULL) {
      ht_key[slot] = key;
      ht_val[slot] = weight;
      used_slots[(*used_len)++] = slot;
      return;
    }
    if (cur == key) {
      ht_val[slot] += weight;
      return;
    }
    slot = (slot + 1) & HT_MASK;
  }
}

static size_t train_bpe(uint32_t *restrict syms, size_t *restrict wlen,
                        const uint64_t *restrict wfreq, uint64_t *restrict ht_key,
                        uint64_t *restrict ht_val, size_t *restrict used_slots,
                        MergeRule *restrict rules, size_t *nrules) {
  *nrules = 0;
  for (size_t step = 0; step < MERGES; step++) {
    size_t used_len = 0;
    for (size_t w = 0; w < NWORDS; w++) {
      size_t len = wlen[w];
      uint64_t wf = wfreq[w];
      if (len >= 2) {
        const uint32_t *row = syms + w * MAX_WLEN;
        for (size_t i = 0; i + 1 < len; i++) {
          add_pair(ht_key, ht_val, used_slots, &used_len, row[i], row[i + 1], wf);
        }
      }
    }
    uint64_t best_key = 0, best_freq = 0;
    for (size_t idx = 0; idx < used_len; idx++) {
      size_t slot = used_slots[idx];
      uint64_t f = ht_val[slot];
      uint64_t k = ht_key[slot];
      if (f > best_freq || (f == best_freq && f > 0 && k < best_key)) {
        best_freq = f;
        best_key = k;
      }
      ht_key[slot] = 0;
      ht_val[slot] = 0;
    }
    if (best_freq == 0) break;
    uint64_t raw = best_key - 1ULL;
    uint32_t left = (uint32_t)(raw >> 32);
    uint32_t right = (uint32_t)(raw & 0xffffffffULL);
    uint32_t new_id = (uint32_t)(256 + step);
    rules[(*nrules)++] = (MergeRule){left, right, new_id, best_freq};
    for (size_t w = 0; w < NWORDS; w++) {
      size_t len = wlen[w];
      if (len >= 2) {
        uint32_t *row = syms + w * MAX_WLEN;
        size_t rd = 0, wr = 0;
        while (rd < len) {
          if (rd + 1 < len && row[rd] == left && row[rd + 1] == right) {
            row[wr++] = new_id;
            rd += 2;
          } else {
            row[wr++] = row[rd++];
          }
        }
        wlen[w] = wr;
      }
    }
  }
  size_t total = 0;
  for (size_t w = 0; w < NWORDS; w++) total += wlen[w];
  return total;
}

int main(void) {
  uint32_t *syms = (uint32_t *)calloc(NWORDS * MAX_WLEN, sizeof(uint32_t));
  size_t *wlen = (size_t *)calloc(NWORDS, sizeof(size_t));
  uint64_t *wfreq = (uint64_t *)calloc(NWORDS, sizeof(uint64_t));
  uint64_t *ht_key = (uint64_t *)calloc(HT_CAP, sizeof(uint64_t));
  uint64_t *ht_val = (uint64_t *)calloc(HT_CAP, sizeof(uint64_t));
  size_t *used_slots = (size_t *)calloc(HT_CAP, sizeof(size_t));
  MergeRule *rules = (MergeRule *)calloc(MERGES, sizeof(MergeRule));
  if (!syms || !wlen || !wfreq || !ht_key || !ht_val || !used_slots || !rules) return 1;

  uint64_t checksum = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    init_corpus(syms, wlen, wfreq, 0x6800b9e000001234ULL + (uint64_t)r * 0x9e3779b97f4a7c15ULL);
    size_t nrules = 0;
    size_t total_toks = train_bpe(syms, wlen, wfreq, ht_key, ht_val, used_slots, rules, &nrules);
    checksum = fnv_u64(checksum, (uint64_t)total_toks);
    for (size_t i = 0; i < nrules; i++) {
      checksum = fnv_u64(checksum, (((uint64_t)rules[i].left) << 16) ^ (uint64_t)rules[i].right);
      checksum = fnv_u64(checksum, rules[i].freq);
    }
    for (size_t w = 0; w < NWORDS; w++) checksum = fnv_u64(checksum, (uint64_t)wlen[w]);
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0336_bpe_pair_freq_trainer checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(syms); free(wlen); free(wfreq); free(ht_key); free(ht_val); free(used_slots); free(rules);
  return 0;
}
