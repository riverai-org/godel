#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { TEXT_LEN = 32768, ROUNDS = 12 };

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

static void build_sa_doubling(const uint8_t *restrict text, size_t n,
                              uint32_t *restrict sa, uint32_t *restrict rnk,
                              uint32_t *restrict tmp, uint32_t *restrict sa2,
                              uint32_t *restrict cnt) {
  size_t alpha = 256;
  memset(cnt, 0, alpha * sizeof(uint32_t));
  for (size_t i = 0; i < n; i++) {
    uint8_t c = text[i];
    rnk[i] = c;
    cnt[c]++;
  }
  for (size_t i = 1; i < alpha; i++) cnt[i] += cnt[i - 1];
  for (size_t i = n; i-- > 0;) sa[--cnt[text[i]]] = (uint32_t)i;

  for (size_t step = 1; step < n; step <<= 1) {
    size_t p = 0;
    for (size_t j = n - step; j < n; j++) sa2[p++] = (uint32_t)j;
    for (size_t j = 0; j < n; j++) {
      if (sa[j] >= step) sa2[p++] = sa[j] - (uint32_t)step;
    }
    memset(cnt, 0, alpha * sizeof(uint32_t));
    for (size_t j = 0; j < n; j++) cnt[rnk[sa2[j]]]++;
    for (size_t j = 1; j < alpha; j++) cnt[j] += cnt[j - 1];
    for (size_t j = n; j-- > 0;) {
      uint32_t idx = sa2[j];
      sa[--cnt[rnk[idx]]] = idx;
    }
    tmp[sa[0]] = 0;
    size_t classes = 1;
    for (size_t q = 1; q < n; q++) {
      size_t cur = sa[q], prev = sa[q - 1];
      int64_t cur2 = (cur + step < n) ? (int64_t)rnk[cur + step] : -1;
      int64_t prev2 = (prev + step < n) ? (int64_t)rnk[prev + step] : -1;
      if (rnk[cur] != rnk[prev] || cur2 != prev2) classes++;
      tmp[cur] = (uint32_t)(classes - 1);
    }
    memcpy(rnk, tmp, n * sizeof(uint32_t));
    if (classes == n) break;
    alpha = classes;
  }
}

static uint64_t kasai_lcp_and_analyze(const uint8_t *restrict text, size_t n,
                                      const uint32_t *restrict sa, uint32_t *restrict inv,
                                      uint32_t *restrict lcp, uint32_t *restrict st_val,
                                      size_t *restrict st_idx) {
  for (size_t i = 0; i < n; i++) inv[sa[i]] = (uint32_t)i;
  size_t h = 0;
  for (size_t i = 0; i < n; i++) {
    size_t r = inv[i];
    if (r == 0) {
      lcp[0] = 0;
      h = 0;
    } else {
      size_t j = sa[r - 1];
      while (i + h < n && j + h < n && text[i + h] == text[j + h]) h++;
      lcp[r] = (uint32_t)h;
      if (h > 0) h--;
    }
  }

  uint32_t max_lrs = 0, max_pos = 0;
  uint64_t lcp_sum = 0, lcp_hash = 0xcbf29ce484222325ULL;
  for (size_t i = 1; i < n; i++) {
    uint32_t v = lcp[i];
    lcp_sum += v;
    lcp_hash = fnv_mix(lcp_hash, (uint64_t)v ^ ((uint64_t)i << 16));
    if (v > max_lrs) { max_lrs = v; max_pos = sa[i]; }
  }
  uint64_t total_substrings = ((uint64_t)n * ((uint64_t)n + 1ULL)) / 2ULL;
  uint64_t distinct = total_substrings - lcp_sum;

  size_t head = 0, tail = 0;
  uint32_t max_rep3 = 0;
  for (size_t i = 1; i < n; i++) {
    uint32_t v = lcp[i];
    while (tail > head && st_val[tail - 1] >= v) tail--;
    st_val[tail] = v;
    st_idx[tail] = i;
    tail++;
    if (st_idx[head] + 2 <= i) head++;
    if (i >= 2 && st_val[head] > max_rep3) max_rep3 = st_val[head];
  }

  uint64_t res = fnv_mix(lcp_hash, distinct);
  res = fnv_mix(res, ((uint64_t)max_lrs << 32) | max_pos);
  return fnv_mix(res, max_rep3);
}

static void generate_text(uint8_t *restrict text, size_t n, uint64_t seed) {
  uint64_t rng = seed;
  for (size_t i = 0; i < n; i++) {
    if (i >= 64 && (i & 15) < 9) text[i] = text[i - 53];
    else { rng = splitmix64(rng); text[i] = (uint8_t)('a' + (rng & 7ULL)); }
  }
}

int main(void) {
  uint8_t *text = (uint8_t *)malloc(TEXT_LEN);
  uint32_t *sa = (uint32_t *)malloc(TEXT_LEN * sizeof(uint32_t));
  uint32_t *rnk = (uint32_t *)malloc(TEXT_LEN * sizeof(uint32_t));
  uint32_t *tmp = (uint32_t *)malloc(TEXT_LEN * sizeof(uint32_t));
  uint32_t *sa2 = (uint32_t *)malloc(TEXT_LEN * sizeof(uint32_t));
  uint32_t *cnt = (uint32_t *)malloc((TEXT_LEN + 256) * sizeof(uint32_t));
  uint32_t *lcp = (uint32_t *)malloc(TEXT_LEN * sizeof(uint32_t));
  uint32_t *st_val = (uint32_t *)malloc(TEXT_LEN * sizeof(uint32_t));
  size_t *st_idx = (size_t *)malloc(TEXT_LEN * sizeof(size_t));
  uint64_t checksum = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    generate_text(text, TEXT_LEN, 0x8590987654321fedULL ^ ((uint64_t)r * 0xbf58476d1ce4e5b9ULL));
    build_sa_doubling(text, TEXT_LEN, sa, rnk, tmp, sa2, cnt);
    checksum = fnv_mix(checksum, kasai_lcp_and_analyze(text, TEXT_LEN, sa, rnk, lcp, st_val, st_idx));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0429_kasai_lcp_lrs checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(st_idx); free(st_val); free(lcp); free(cnt);
  free(sa2); free(tmp); free(rnk); free(sa); free(text);
  return 0;
}
