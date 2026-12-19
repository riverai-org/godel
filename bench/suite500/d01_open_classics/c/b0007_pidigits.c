#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static const size_t N_DIGITS = 1500;
static const size_t MAX_LIMBS = 2048;
static const size_t MAX_STEPS = 6000;
static const uint64_t FNV_OFFSET = 14695981039346656037ULL;
static const uint64_t FNV_PRIME = 1099511628211ULL;

static size_t bi_trim(const uint32_t *a, size_t n) {
  while (n > 0 && a[n - 1] == 0) n--;
  return n;
}

static int bi_cmp(const uint32_t *restrict a, size_t alen, const uint32_t *restrict b, size_t blen) {
  if (alen < blen) return -1;
  if (alen > blen) return 1;
  for (size_t i = alen; i > 0; i--) {
    uint32_t av = a[i - 1], bv = b[i - 1];
    if (av < bv) return -1;
    if (av > bv) return 1;
  }
  return 0;
}

static size_t bi_mul_u32(uint32_t *restrict a, size_t alen, uint32_t m) {
  if (alen == 0 || m == 0) return 0;
  uint64_t m64 = (uint64_t)m;
  uint64_t carry = 0;
  for (size_t i = 0; i < alen; i++) {
    uint64_t prod = (uint64_t)a[i] * m64 + carry;
    a[i] = (uint32_t)prod;
    carry = prod >> 32;
  }
  size_t n = alen;
  if (carry != 0 && n < MAX_LIMBS) a[n++] = (uint32_t)carry;
  return n;
}

static size_t bi_add_scaled_into(uint32_t *restrict dst, const uint32_t *restrict a, size_t alen,
                                 const uint32_t *restrict b, size_t blen, uint32_t mult) {
  size_t n = alen > blen ? alen : blen;
  uint64_t m64 = (uint64_t)mult;
  uint64_t carry = 0;
  for (size_t i = 0; i < n; i++) {
    uint64_t av = i < alen ? (uint64_t)a[i] : 0;
    uint64_t bv = i < blen ? (uint64_t)b[i] : 0;
    uint64_t sum = av + bv * m64 + carry;
    dst[i] = (uint32_t)sum;
    carry = sum >> 32;
  }
  size_t out_len = n;
  if (carry != 0 && out_len < MAX_LIMBS) dst[out_len++] = (uint32_t)carry;
  return bi_trim(dst, out_len);
}

static size_t bi_sub_into(uint32_t *restrict dst, const uint32_t *restrict a, size_t alen,
                          const uint32_t *restrict b, size_t blen) {
  uint64_t borrow = 0;
  for (size_t i = 0; i < alen; i++) {
    uint64_t av = (uint64_t)a[i];
    uint64_t bv = (i < blen ? (uint64_t)b[i] : 0) + borrow;
    if (av >= bv) {
      dst[i] = (uint32_t)(av - bv);
      borrow = 0;
    } else {
      dst[i] = (uint32_t)(((1ULL << 32) + av) - bv);
      borrow = 1;
    }
  }
  return bi_trim(dst, alen);
}

static size_t bi_mul_u32_into(uint32_t *restrict dst, const uint32_t *restrict a,
                              size_t alen, uint32_t m) {
  if (alen == 0 || m == 0) return 0;
  uint64_t m64 = (uint64_t)m;
  uint64_t carry = 0;
  for (size_t i = 0; i < alen; i++) {
    uint64_t prod = (uint64_t)a[i] * m64 + carry;
    dst[i] = (uint32_t)prod;
    carry = prod >> 32;
  }
  size_t n = alen;
  if (carry != 0 && n < MAX_LIMBS) dst[n++] = (uint32_t)carry;
  return n;
}

static uint32_t bi_div_small(const uint32_t *restrict a, size_t alen,
                             const uint32_t *restrict b, size_t blen, uint32_t *restrict prod) {
  if (bi_cmp(a, alen, b, blen) < 0) return 0;
  uint64_t top_b = (uint64_t)b[blen - 1];
  uint32_t q = 0;
  if (alen == blen) {
    uint64_t est = top_b > 0 ? ((uint64_t)a[alen - 1] / top_b) : 15;
    q = est > 15 ? 15 : (uint32_t)est;
  } else if (alen == blen + 1) {
    uint64_t top_a = ((uint64_t)a[alen - 1] << 32) | (uint64_t)a[alen - 2];
    uint64_t est = top_b > 0 ? (top_a / top_b) : 15;
    q = est > 15 ? 15 : (uint32_t)est;
  } else {
    q = 15;
  }
  while (q > 0) {
    size_t plen = bi_mul_u32_into(prod, b, blen, q);
    if (bi_cmp(prod, plen, a, alen) <= 0) break;
    q--;
  }
  while (q < 15) {
    size_t plen = bi_mul_u32_into(prod, b, blen, q + 1);
    if (bi_cmp(prod, plen, a, alen) > 0) break;
    q++;
  }
  return q;
}

static uint64_t compute_pidigits_1500(uint32_t *restrict num, uint32_t *restrict acc, uint32_t *restrict den,
                                      uint32_t *restrict tmp1, uint32_t *restrict tmp2) {
  num[0] = 1;
  size_t num_len = 1;
  size_t acc_len = 0;
  bool acc_neg = false;
  den[0] = 1;
  size_t den_len = 1;
  uint32_t k = 0;
  size_t emitted = 0;
  size_t steps = 0;
  uint64_t prefix10 = 0;
  uint64_t h = FNV_OFFSET;

  while (emitted < N_DIGITS && steps < MAX_STEPS) {
    steps++;
    k++;
    uint32_t k2 = k * 2u + 1u;
    if (acc_neg) {
      size_t t2len = bi_mul_u32_into(tmp1, num, num_len, 2);
      if (bi_cmp(tmp1, t2len, acc, acc_len) >= 0) {
        acc_len = bi_sub_into(tmp2, tmp1, t2len, acc, acc_len);
        memcpy(acc, tmp2, acc_len * sizeof(uint32_t));
        acc_neg = false;
      } else {
        acc_len = bi_sub_into(tmp2, acc, acc_len, tmp1, t2len);
        memcpy(acc, tmp2, acc_len * sizeof(uint32_t));
      }
    } else {
      acc_len = bi_add_scaled_into(tmp1, acc, acc_len, num, num_len, 2);
      memcpy(acc, tmp1, acc_len * sizeof(uint32_t));
    }
    acc_len = bi_mul_u32(acc, acc_len, k2);
    if (acc_len == 0) acc_neg = false;
    den_len = bi_mul_u32(den, den_len, k2);
    num_len = bi_mul_u32(num, num_len, k);

    if (!acc_neg && bi_cmp(num, num_len, acc, acc_len) <= 0) {
      size_t t3_len = bi_add_scaled_into(tmp1, acc, acc_len, num, num_len, 3);
      uint32_t d3 = bi_div_small(tmp1, t3_len, den, den_len, tmp2);
      size_t t4_len = bi_add_scaled_into(tmp1, acc, acc_len, num, num_len, 4);
      uint32_t d4 = bi_div_small(tmp1, t4_len, den, den_len, tmp2);
      if (d3 == d4) {
        if (emitted < 10) prefix10 = prefix10 * 10ULL + (uint64_t)d3;
        h = (h ^ ((uint64_t)'0' + (uint64_t)d3)) * FNV_PRIME;
        emitted++;
        size_t dmul_len = bi_mul_u32_into(tmp1, den, den_len, d3);
        if (bi_cmp(acc, acc_len, tmp1, dmul_len) >= 0) {
          acc_len = bi_sub_into(tmp2, acc, acc_len, tmp1, dmul_len);
          memcpy(acc, tmp2, acc_len * sizeof(uint32_t));
          acc_neg = false;
        } else {
          acc_len = bi_sub_into(tmp2, tmp1, dmul_len, acc, acc_len);
          memcpy(acc, tmp2, acc_len * sizeof(uint32_t));
          acc_neg = (acc_len > 0);
        }
        acc_len = bi_mul_u32(acc, acc_len, 10);
        if (acc_len == 0) acc_neg = false;
        num_len = bi_mul_u32(num, num_len, 10);
      }
    }
  }
  if (emitted != N_DIGITS || prefix10 != 3141592653ULL) return 0;
  return h;
}

int main(void) {
  uint32_t *num = (uint32_t *)calloc(MAX_LIMBS, sizeof(uint32_t));
  uint32_t *acc = (uint32_t *)calloc(MAX_LIMBS, sizeof(uint32_t));
  uint32_t *den = (uint32_t *)calloc(MAX_LIMBS, sizeof(uint32_t));
  uint32_t *tmp1 = (uint32_t *)calloc(MAX_LIMBS, sizeof(uint32_t));
  uint32_t *tmp2 = (uint32_t *)calloc(MAX_LIMBS, sizeof(uint32_t));
  uint64_t t0 = clock_ns();
  uint64_t checksum = compute_pidigits_1500(num, acc, den, tmp1, tmp2);
  uint64_t t1 = clock_ns();
  printf("RESULT b0007_pidigits checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(num); free(acc); free(den); free(tmp1); free(tmp2);
  return 0;
}
