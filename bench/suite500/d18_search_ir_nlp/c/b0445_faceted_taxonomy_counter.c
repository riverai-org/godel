#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
  N_DOCS = 65536,
  N_WORDS = 1024,
  N_NODES = 585,
  N_BRANDS = 64,
  N_PRICE_BUCKETS = 8,
  N_QUERIES = 300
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

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) {
  return (h ^ v) * 0x100000001b3ULL;
}

typedef struct {
  uint16_t leaf_cat;
  uint8_t brand;
  uint8_t price_bin;
} DocFacets;

int main(void) {
  uint16_t parent[N_NODES];
  parent[0] = 0;
  for (size_t i = 1; i < N_NODES; i++) parent[i] = (uint16_t)((i - 1) / 8);

  DocFacets *docs = (DocFacets *)malloc(N_DOCS * sizeof(DocFacets));
  uint64_t rng = 0x8840123456789abcULL;
  for (size_t i = 0; i < N_DOCS; i++) {
    rng = splitmix64(rng);
    docs[i] = (DocFacets){ (uint16_t)(73 + (rng & 511ULL)), (uint8_t)((rng >> 12) & 63ULL), (uint8_t)((rng >> 20) & 7ULL) };
  }
  uint64_t *fbits = (uint64_t *)malloc(16 * N_WORDS * sizeof(uint64_t));
  for (size_t i = 0; i < 16 * N_WORDS; i++) {
    rng = splitmix64(rng);
    fbits[i] = rng & splitmix64(rng ^ 0x5a5a5a5aULL);
  }

  uint32_t cat_cnt[N_NODES], brand_cnt[N_BRANDS], price_cnt[N_PRICE_BUCKETS];
  rng = 0x884deadbeef4321ULL;
  uint64_t checksum = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t q = 0; q < N_QUERIES; q++) {
    rng = splitmix64(rng);
    const uint64_t *restrict b0 = fbits + ((rng & 15ULL) * N_WORDS);
    const uint64_t *restrict b1 = fbits + (((rng >> 8) & 15ULL) * N_WORDS);
    const uint64_t *restrict b2 = fbits + (((rng >> 16) & 15ULL) * N_WORDS);
    memset(cat_cnt, 0, sizeof(cat_cnt));
    memset(brand_cnt, 0, sizeof(brand_cnt));
    memset(price_cnt, 0, sizeof(price_cnt));
    uint64_t matched = 0;
    for (size_t w = 0; w < N_WORDS; w++) {
      uint64_t word = (b0[w] | b1[w]) & b2[w];
      size_t base = w << 6;
      while (word != 0) {
        unsigned tz = (unsigned)__builtin_ctzll(word);
        word &= (word - 1ULL);
        DocFacets df = docs[base + tz];
        cat_cnt[df.leaf_cat]++;
        brand_cnt[df.brand]++;
        price_cnt[df.price_bin]++;
        matched++;
      }
    }
    for (size_t node = N_NODES - 1; node > 0; node--) {
      if (cat_cnt[node]) cat_cnt[parent[node]] += cat_cnt[node];
    }
    uint64_t top_l1 = 0;
    for (size_t i = 1; i < 9; i++) top_l1 = fnv_mix(top_l1, cat_cnt[i]);
    size_t best_b = 0;
    for (size_t b = 1; b < N_BRANDS; b++) if (brand_cnt[b] > brand_cnt[best_b]) best_b = b;
    uint64_t price_h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < N_PRICE_BUCKETS; i++) price_h = fnv_mix(price_h, price_cnt[i]);
    checksum = fnv_mix(checksum, fnv_mix(fnv_mix(top_l1, price_h), ((uint64_t)cat_cnt[0] << 16) ^ best_b ^ matched));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0445_faceted_taxonomy_counter checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(fbits); free(docs);
  return 0;
}
