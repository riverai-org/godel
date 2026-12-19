#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { SIGMA = 5, OCC_STEP = 64 };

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

static uint32_t *build_sa(const uint8_t *restrict text, size_t n) {
  uint32_t *sa = (uint32_t *)malloc(n * sizeof(uint32_t));
  uint32_t *rk = (uint32_t *)malloc(n * sizeof(uint32_t));
  uint32_t *tmp = (uint32_t *)malloc(n * sizeof(uint32_t));
  uint32_t *order = (uint32_t *)malloc(n * sizeof(uint32_t));
  size_t cnt_cap = n + 1 > 16 ? n + 1 : 16;
  uint32_t *cnt = (uint32_t *)calloc(cnt_cap, sizeof(uint32_t));

  for (size_t i = 0; i < n; i++) {
    rk[i] = text[i];
    sa[i] = (uint32_t)i;
  }
  size_t classes = SIGMA;
  for (size_t step = 1, iters = 0; step < n && iters < 24; step <<= 1, iters++) {
    memset(cnt, 0, classes * sizeof(uint32_t));
    for (size_t i = 0; i < n; i++) {
      size_t key2 = (i + step < n) ? rk[i + step] : 0;
      cnt[key2]++;
    }
    for (size_t c = 1; c < classes; c++) cnt[c] += cnt[c - 1];
    for (size_t i = n; i > 0; i--) {
      size_t idx = i - 1;
      size_t key2 = (idx + step < n) ? rk[idx + step] : 0;
      order[--cnt[key2]] = (uint32_t)idx;
    }

    memset(cnt, 0, classes * sizeof(uint32_t));
    for (size_t i = 0; i < n; i++) cnt[rk[order[i]]]++;
    for (size_t c = 1; c < classes; c++) cnt[c] += cnt[c - 1];
    for (size_t i = n; i > 0; i--) {
      uint32_t pos = order[i - 1];
      sa[--cnt[rk[pos]]] = pos;
    }

    tmp[sa[0]] = 0;
    size_t nc = 1;
    for (size_t k = 1; k < n; k++) {
      uint32_t prev = sa[k - 1], cur = sa[k];
      uint32_t p2 = (prev + step < n) ? rk[prev + step] : 0;
      uint32_t c2 = (cur + step < n) ? rk[cur + step] : 0;
      if (rk[prev] != rk[cur] || p2 != c2) nc++;
      tmp[cur] = (uint32_t)(nc - 1);
    }
    memcpy(rk, tmp, n * sizeof(uint32_t));
    classes = nc;
    if (classes >= n) break;
  }

  free(rk);
  free(tmp);
  free(order);
  free(cnt);
  return sa;
}

static inline size_t occ_rank(const uint8_t *restrict bwt, const uint32_t *restrict occ,
                              size_t sym, size_t pos) {
  size_t blk = pos / OCC_STEP;
  size_t count = occ[blk * SIGMA + sym];
  size_t start = blk * OCC_STEP;
  for (size_t i = start; i < pos; i++) {
    if (bwt[i] == sym) count++;
  }
  return count;
}

int main(void) {
  const size_t n_body = 32768;
  const size_t n = n_body + 1;
  uint8_t *text = (uint8_t *)malloc(n);
  uint64_t rng = 0x0557f101ULL;
  for (size_t i = 0; i < n_body; i++) {
    rng = splitmix64(rng);
    text[i] = (uint8_t)((rng & 3ULL) + 1ULL);
  }
  text[n_body] = 0;

  const size_t num_q = 4096, kmer_len = 12;
  uint8_t *queries = (uint8_t *)malloc(num_q * kmer_len);
  for (size_t q = 0; q < num_q; q++) {
    rng = splitmix64(rng);
    size_t pos = (size_t)(rng % (uint64_t)(n_body - kmer_len));
    int mutate = (q & 3) == 3;
    for (size_t j = 0; j < kmer_len; j++) queries[q * kmer_len + j] = text[pos + j];
    if (mutate) {
      size_t p = q % kmer_len;
      queries[q * kmer_len + p] = (uint8_t)((queries[q * kmer_len + p] & 3u) + 1u);
    }
  }

  uint64_t t0 = clock_ns();
  uint32_t *sa = build_sa(text, n);
  uint8_t *bwt = (uint8_t *)malloc(n);
  uint32_t c_tbl[SIGMA + 1] = {0};
  size_t n_blks = (n / OCC_STEP) + 2;
  uint32_t *occ = (uint32_t *)calloc(n_blks * SIGMA, sizeof(uint32_t));
  uint32_t running[SIGMA] = {0};

  for (size_t i = 0; i < n; i++) {
    if ((i % OCC_STEP) == 0) {
      size_t blk = i / OCC_STEP;
      for (size_t s = 0; s < SIGMA; s++) occ[blk * SIGMA + s] = running[s];
    }
    uint32_t idx = sa[i];
    uint8_t ch = idx == 0 ? text[n - 1] : text[idx - 1];
    bwt[i] = ch;
    running[ch]++;
  }
  size_t end_blk = (n + OCC_STEP - 1) / OCC_STEP;
  for (size_t s = 0; s < SIGMA; s++) occ[end_blk * SIGMA + s] = running[s];
  uint32_t acc = 0;
  for (size_t s = 0; s < SIGMA; s++) {
    c_tbl[s] = acc;
    acc += running[s];
  }
  c_tbl[SIGMA] = acc;

  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t rep = 0; rep < 3; rep++) {
    for (size_t q = 0; q < num_q; q++) {
      size_t l = 0, r = n;
      const uint8_t *qptr = queries + q * kmer_len;
      for (size_t step = kmer_len; step > 0 && l < r; step--) {
        size_t sym = qptr[step - 1];
        size_t cbase = c_tbl[sym];
        l = cbase + occ_rank(bwt, occ, sym, l);
        r = cbase + occ_rank(bwt, occ, sym, r);
      }
      size_t cnt_hits = r > l ? r - l : 0;
      uint64_t first_pos = cnt_hits > 0 ? (uint64_t)sa[l] : 0xffffffffULL;
      checksum = (checksum ^ (uint64_t)cnt_hits ^ (first_pos << 16)) * 0x100000001b3ULL;
    }
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0276_fm_index_backward_search checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(text);
  free(queries);
  free(sa);
  free(bwt);
  free(occ);
  return 0;
}
