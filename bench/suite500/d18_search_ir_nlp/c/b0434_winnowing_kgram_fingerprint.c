#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_DOCS = 512, DOC_LEN = 2048, K_GRAM = 16, WIN_W = 24, HT_SIZE = 65536, HT_MASK = 65535 };
static const uint64_t BASE_P = 1315423911ULL;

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
  uint64_t dq_hash[DOC_LEN];
  size_t dq_pos[DOC_LEN];
  uint64_t fp_keys[HT_SIZE];
  uint32_t fp_docs[HT_SIZE];
  uint16_t fp_cnt[HT_SIZE];
} WinnowWork;

static inline uint64_t record_fp(WinnowWork *restrict w, uint64_t fp, uint32_t doc_id) {
  if (fp == 0) fp = 1;
  size_t slot = (size_t)splitmix64(fp) & HT_MASK;
  for (size_t probe = 0; probe < 64; probe++) {
    uint64_t cur = w->fp_keys[slot];
    if (cur == 0) {
      w->fp_keys[slot] = fp;
      w->fp_docs[slot] = doc_id;
      w->fp_cnt[slot] = 1;
      return 0;
    }
    if (cur == fp) {
      if (w->fp_docs[slot] != doc_id) {
        w->fp_docs[slot] = doc_id;
        return w->fp_cnt[slot]++;
      }
      return 0;
    }
    slot = (slot + 1) & HT_MASK;
  }
  return 0;
}

static uint64_t fingerprint_doc(WinnowWork *restrict w, const uint8_t *restrict doc,
                                size_t n, uint32_t doc_id, uint64_t high_pow) {
  uint64_t roll = 0;
  for (size_t i = 0; i < K_GRAM; i++) roll = roll * BASE_P + doc[i];
  size_t head = 0, tail = 0, last_picked = n + 1;
  uint64_t fp_count = 0, overlap = 0;
  size_t n_grams = n - K_GRAM + 1;

  for (size_t g = 0; g < n_grams; g++) {
    if (g > 0) roll = (roll - (uint64_t)doc[g - 1] * high_pow) * BASE_P + doc[g + K_GRAM - 1];
    uint64_t h = splitmix64(roll);
    while (tail > head && w->dq_hash[tail - 1] >= h) tail--;
    w->dq_hash[tail] = h;
    w->dq_pos[tail] = g;
    tail++;
    if (g >= WIN_W && w->dq_pos[head] <= g - WIN_W) head++;
    if (g + 1 >= WIN_W) {
      size_t pick_pos = w->dq_pos[head];
      if (pick_pos != last_picked) {
        last_picked = pick_pos;
        fp_count++;
        overlap += record_fp(w, w->dq_hash[head], doc_id);
      }
    }
  }
  return (fp_count << 24) ^ overlap;
}

int main(void) {
  uint8_t *docs = (uint8_t *)malloc(N_DOCS * DOC_LEN);
  uint64_t rng = 0x8690123456789abcULL;
  for (size_t d = 0; d < N_DOCS; d++) {
    uint8_t *base = docs + d * DOC_LEN;
    for (size_t i = 0; i < DOC_LEN; i++) { rng = splitmix64(rng); base[i] = (uint8_t)('a' + (rng % 26ULL)); }
    if (d >= 12 && (d & 3) == 0) {
      const uint8_t *src = docs + (d - 9) * DOC_LEN + ((d * 53) % (DOC_LEN - 256));
      memcpy(base + ((d * 97) % (DOC_LEN - 256)), src, 256);
    }
  }
  uint64_t high_pow = 1;
  for (size_t i = 0; i < K_GRAM - 1; i++) high_pow *= BASE_P;
  WinnowWork *work = (WinnowWork *)calloc(1, sizeof(WinnowWork));
  uint64_t checksum = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t d = 0; d < N_DOCS; d++) {
    checksum = fnv_mix(checksum, fingerprint_doc(work, docs + d * DOC_LEN, DOC_LEN, (uint32_t)(d + 1), high_pow));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0434_winnowing_kgram_fingerprint checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(work); free(docs);
  return 0;
}
