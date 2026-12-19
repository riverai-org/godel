#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { TEXT_LEN = 65536, N_QUERIES = 40000 };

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
  uint8_t *text;
  uint32_t *sa;
  uint32_t *lcp_l;
  uint32_t *lcp_r;
  size_t n;
} EnhancedSA;

static uint32_t fill_lcp_lr(const uint32_t *restrict lcp, uint32_t *restrict lcp_l,
                            uint32_t *restrict lcp_r, size_t l, size_t r) {
  if (r - l <= 1) return lcp[r];
  size_t mid = l + ((r - l) >> 1);
  uint32_t lv = fill_lcp_lr(lcp, lcp_l, lcp_r, l, mid);
  uint32_t rv = fill_lcp_lr(lcp, lcp_l, lcp_r, mid, r);
  lcp_l[mid] = lv;
  lcp_r[mid] = rv;
  return lv < rv ? lv : rv;
}

static EnhancedSA esa_build(size_t n, uint64_t seed) {
  EnhancedSA esa;
  esa.n = n;
  esa.text = (uint8_t *)malloc(n);
  uint64_t rng = seed;
  for (size_t i = 0; i < n; i++) {
    if (i >= 40 && (i & 7) < 4) esa.text[i] = esa.text[i - 37];
    else { rng = splitmix64(rng); esa.text[i] = (uint8_t)('a' + (rng & 15ULL)); }
  }

  esa.sa = (uint32_t *)malloc(n * sizeof(uint32_t));
  uint32_t *rnk = (uint32_t *)malloc(n * sizeof(uint32_t));
  uint32_t *tmp = (uint32_t *)malloc(n * sizeof(uint32_t));
  uint32_t *sa2 = (uint32_t *)malloc(n * sizeof(uint32_t));
  uint32_t *cnt = (uint32_t *)calloc(n + 256, sizeof(uint32_t));

  size_t alpha = 256;
  for (size_t i = 0; i < n; i++) {
    uint8_t c = esa.text[i];
    rnk[i] = c;
    cnt[c]++;
  }
  for (size_t i = 1; i < alpha; i++) cnt[i] += cnt[i - 1];
  for (size_t i = n; i-- > 0;) esa.sa[--cnt[esa.text[i]]] = (uint32_t)i;

  for (size_t step = 1; step < n; step <<= 1) {
    size_t p = 0;
    for (size_t j = n - step; j < n; j++) sa2[p++] = (uint32_t)j;
    for (size_t j = 0; j < n; j++) {
      if (esa.sa[j] >= step) sa2[p++] = esa.sa[j] - (uint32_t)step;
    }
    memset(cnt, 0, alpha * sizeof(uint32_t));
    for (size_t j = 0; j < n; j++) cnt[rnk[sa2[j]]]++;
    for (size_t j = 1; j < alpha; j++) cnt[j] += cnt[j - 1];
    for (size_t j = n; j-- > 0;) {
      uint32_t idx = sa2[j];
      esa.sa[--cnt[rnk[idx]]] = idx;
    }
    tmp[esa.sa[0]] = 0;
    size_t classes = 1;
    for (size_t q = 1; q < n; q++) {
      size_t cur = esa.sa[q], prev = esa.sa[q - 1];
      int64_t cur2 = (cur + step < n) ? (int64_t)rnk[cur + step] : -1;
      int64_t prev2 = (prev + step < n) ? (int64_t)rnk[prev + step] : -1;
      if (rnk[cur] != rnk[prev] || cur2 != prev2) classes++;
      tmp[cur] = (uint32_t)(classes - 1);
    }
    memcpy(rnk, tmp, n * sizeof(uint32_t));
    if (classes == n) break;
    alpha = classes;
  }

  uint32_t *lcp = (uint32_t *)calloc(n, sizeof(uint32_t));
  for (size_t k = 0; k < n; k++) rnk[esa.sa[k]] = (uint32_t)k;
  size_t h = 0;
  for (size_t k = 0; k < n; k++) {
    size_t r = rnk[k];
    if (r == 0) { lcp[0] = 0; h = 0; }
    else {
      size_t j = esa.sa[r - 1];
      while (k + h < n && j + h < n && esa.text[k + h] == esa.text[j + h]) h++;
      lcp[r] = (uint32_t)h;
      if (h > 0) h--;
    }
  }

  esa.lcp_l = (uint32_t *)calloc(n, sizeof(uint32_t));
  esa.lcp_r = (uint32_t *)calloc(n, sizeof(uint32_t));
  fill_lcp_lr(lcp, esa.lcp_l, esa.lcp_r, 0, n - 1);

  free(lcp); free(cnt); free(sa2); free(tmp); free(rnk);
  return esa;
}

static inline int lcp_pat_at(const EnhancedSA *restrict esa, const uint8_t *restrict pat,
                             size_t m, size_t suf, size_t start_k, size_t *restrict k_out) {
  size_t n = esa->n, k = start_k;
  const uint8_t *restrict t = esa->text;
  while (k < m && suf + k < n && t[suf + k] == pat[k]) k++;
  *k_out = k;
  if (k == m) return 0;
  return (suf + k >= n || t[suf + k] < pat[k]) ? -1 : 1;
}

static size_t bound_lcp(const EnhancedSA *restrict esa, const uint8_t *restrict pat,
                        size_t m, int upper) {
  size_t n = esa->n, ll = 0, lr = 0;
  int c0 = lcp_pat_at(esa, pat, m, esa->sa[0], 0, &ll);
  if (upper ? (c0 > 0) : (c0 >= 0)) return 0;
  int c1 = lcp_pat_at(esa, pat, m, esa->sa[n - 1], 0, &lr);
  if (upper ? (c1 <= 0) : (c1 < 0)) return n;
  size_t l = 0, r = n - 1;
  while (r - l > 1) {
    size_t mid = l + ((r - l) >> 1);
    int cmp;
    size_t lm;
    if (ll >= lr) {
      size_t ml = esa->lcp_l[mid];
      if (ml > ll) { lm = ll; cmp = -1; }
      else if (ml < ll) { lm = ml; cmp = 1; }
      else { cmp = lcp_pat_at(esa, pat, m, esa->sa[mid], ll, &lm); }
    } else {
      size_t mr = esa->lcp_r[mid];
      if (mr > lr) { lm = lr; cmp = 1; }
      else if (mr < lr) { lm = mr; cmp = -1; }
      else { cmp = lcp_pat_at(esa, pat, m, esa->sa[mid], lr, &lm); }
    }
    if (upper ? (cmp <= 0) : (cmp < 0)) { l = mid; ll = lm; }
    else { r = mid; lr = lm; }
  }
  return r;
}

int main(void) {
  EnhancedSA esa = esa_build(TEXT_LEN, 0x860a5a5123456789ULL);
  uint8_t pat[24];
  uint64_t rng = 0x860cafe01020304ULL;
  uint64_t checksum = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t q = 0; q < N_QUERIES; q++) {
    rng = splitmix64(rng);
    size_t plen = 4 + ((q * 3) % 16);
    size_t pos = (size_t)(rng % (TEXT_LEN - plen));
    memcpy(pat, esa.text + pos, plen);
    if ((q & 7) == 0) {
      pat[plen - 1] = (uint8_t)('a' + (((pat[plen - 1] - 'a') + 1U) & 15U));
    }
    size_t lb = bound_lcp(&esa, pat, plen, 0);
    size_t ub = bound_lcp(&esa, pat, plen, 1);
    uint64_t cnt = (uint64_t)(ub - lb);
    uint64_t first_sa = (lb < ub) ? esa.sa[lb] : 0ULL;
    checksum = fnv_mix(checksum, (cnt << 24) ^ first_sa ^ (uint64_t)lb);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0430_enhanced_suffix_array_search checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(esa.lcp_r); free(esa.lcp_l); free(esa.sa); free(esa.text);
  return 0;
}
