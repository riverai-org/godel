#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 20 (`b0477_bigint_karatsuba_toom3`): Multi-limb BigInt
   multiplication dispatching across schoolbook, Karatsuba, and Toom-3 (5-point
   evaluation/interpolation) over 32-bit limbs. */

enum {
  KARATSUBA_CUTOFF = 16,
  TOOM3_CUTOFF = 48,
  LIMB_COUNT = 144,
  TRIALS = 600
};

static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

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

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static void mul_schoolbook(const uint32_t *restrict a, size_t na, const uint32_t *restrict b,
                           size_t nb, uint32_t *restrict out) {
  memset(out, 0, (na + nb) * sizeof(uint32_t));
  for (size_t i = 0; i < na; i++) {
    uint64_t ai = (uint64_t)a[i];
    uint64_t carry = 0;
    for (size_t j = 0; j < nb; j++) {
      uint64_t cur = (uint64_t)out[i + j] + ai * (uint64_t)b[j] + carry;
      out[i + j] = (uint32_t)(cur & 0xffffffffULL);
      carry = cur >> 32;
    }
    out[i + nb] = (uint32_t)(carry & 0xffffffffULL);
  }
}

static void add_into(uint32_t *restrict dst, size_t dst_len, const uint32_t *restrict src,
                     size_t src_len, size_t shift) {
  uint64_t carry = 0;
  for (size_t i = 0; i < src_len; i++) {
    size_t idx = shift + i;
    uint64_t s = (uint64_t)dst[idx] + (uint64_t)src[i] + carry;
    dst[idx] = (uint32_t)(s & 0xffffffffULL);
    carry = s >> 32;
  }
  size_t pos = shift + src_len;
  while (carry != 0 && pos < dst_len) {
    uint64_t s = (uint64_t)dst[pos] + carry;
    dst[pos] = (uint32_t)(s & 0xffffffffULL);
    carry = s >> 32;
    pos++;
  }
}

static void sub_inplace(uint32_t *restrict dst, size_t dst_len, const uint32_t *restrict src,
                        size_t src_len) {
  int64_t borrow = 0;
  for (size_t i = 0; i < src_len; i++) {
    int64_t diff = (int64_t)dst[i] - (int64_t)src[i] - borrow;
    if (diff < 0) {
      dst[i] = (uint32_t)(diff + 4294967296LL);
      borrow = 1;
    } else {
      dst[i] = (uint32_t)diff;
      borrow = 0;
    }
  }
  size_t pos = src_len;
  while (borrow != 0 && pos < dst_len) {
    int64_t diff = (int64_t)dst[pos] - borrow;
    if (diff < 0) {
      dst[pos] = (uint32_t)(diff + 4294967296LL);
      borrow = 1;
    } else {
      dst[pos] = (uint32_t)diff;
      borrow = 0;
    }
    pos++;
  }
}

static void add_slices(const uint32_t *a, size_t na, const uint32_t *b, size_t nb, uint32_t *out,
                       size_t nout) {
  uint64_t carry = 0;
  for (size_t i = 0; i < nout; i++) {
    uint64_t av = i < na ? (uint64_t)a[i] : 0ULL;
    uint64_t bv = i < nb ? (uint64_t)b[i] : 0ULL;
    uint64_t s = av + bv + carry;
    out[i] = (uint32_t)(s & 0xffffffffULL);
    carry = s >> 32;
  }
}

static bool signed_sub(const uint32_t *a, size_t na, const uint32_t *b, size_t nb, uint32_t *out,
                       size_t nout) {
  int cmp = 0;
  for (size_t idx = nout; idx > 0 && cmp == 0;) {
    idx--;
    uint32_t av = idx < na ? a[idx] : 0U;
    uint32_t bv = idx < nb ? b[idx] : 0U;
    if (av > bv) cmp = 1;
    else if (av < bv) cmp = -1;
  }
  bool neg = cmp < 0;
  int64_t borrow = 0;
  for (size_t i = 0; i < nout; i++) {
    int64_t av = i < na ? (int64_t)a[i] : 0LL;
    int64_t bv = i < nb ? (int64_t)b[i] : 0LL;
    int64_t diff = neg ? (bv - av - borrow) : (av - bv - borrow);
    if (diff < 0) {
      out[i] = (uint32_t)(diff + 4294967296LL);
      borrow = 1;
    } else {
      out[i] = (uint32_t)diff;
      borrow = 0;
    }
  }
  return neg;
}

static void mul_karatsuba(const uint32_t *a, const uint32_t *b, size_t n, uint32_t *out,
                          uint32_t *tmp) {
  if (n <= KARATSUBA_CUTOFF) {
    mul_schoolbook(a, n, b, n, out);
    return;
  }
  size_t m = n >> 1;
  size_t hi_len = n - m;
  size_t sum_len = hi_len + 1;
  size_t prod_len = sum_len * 2;
  uint32_t *z0 = tmp;
  uint32_t *z2 = z0 + m * 2;
  uint32_t *sa = z2 + hi_len * 2;
  uint32_t *sb = sa + sum_len;
  uint32_t *z1 = sb + sum_len;
  uint32_t *sub = z1 + prod_len;

  mul_karatsuba(a, b, m, z0, sub);
  mul_karatsuba(a + m, b + m, hi_len, z2, sub);
  add_slices(a, m, a + m, hi_len, sa, sum_len);
  add_slices(b, m, b + m, hi_len, sb, sum_len);
  mul_karatsuba(sa, sb, sum_len, z1, sub);
  sub_inplace(z1, prod_len, z0, m * 2);
  sub_inplace(z1, prod_len, z2, hi_len * 2);

  memset(out, 0, n * 2 * sizeof(uint32_t));
  add_into(out, n * 2, z0, m * 2, 0);
  add_into(out, n * 2, z1, prod_len, m);
  add_into(out, n * 2, z2, hi_len * 2, m * 2);
}

static void div_exact_3(uint32_t *restrict x, size_t n) {
  uint64_t rem = 0;
  for (size_t i = n; i > 0;) {
    i--;
    uint64_t cur = (rem << 32) | (uint64_t)x[i];
    x[i] = (uint32_t)(cur / 3ULL);
    rem = cur % 3ULL;
  }
}

static void shr1(uint32_t *restrict x, size_t n) {
  uint32_t carry = 0;
  for (size_t i = n; i > 0;) {
    i--;
    uint32_t v = x[i];
    x[i] = (v >> 1) | (carry << 31);
    carry = v & 1U;
  }
}

static void mul_toom3(const uint32_t *restrict a, const uint32_t *restrict b, size_t n,
                      uint32_t *restrict out, uint32_t *restrict scratch) {
  if (n < TOOM3_CUTOFF || (n % 3) != 0) {
    mul_karatsuba(a, b, n, out, scratch);
    return;
  }
  size_t k = n / 3;
  size_t m = k + 2;
  size_t p_len = m * 2;
  const uint32_t *a0 = a, *a1 = a + k, *a2 = a + 2 * k;
  const uint32_t *b0 = b, *b1 = b + k, *b2 = b + 2 * k;

  uint32_t *p0 = scratch;
  uint32_t *p1 = p0 + p_len;
  uint32_t *pm1 = p1 + p_len;
  uint32_t *p2 = pm1 + p_len;
  uint32_t *pinf = p2 + p_len;
  uint32_t *ea = pinf + p_len;
  uint32_t *eb = ea + m;
  uint32_t *ta = eb + m;
  uint32_t *tb = ta + m;
  uint32_t *r1 = tb + m;
  uint32_t *r2 = r1 + p_len;
  uint32_t *r3 = r2 + p_len;
  uint32_t *ktmp = r3 + p_len;

  memset(p0, 0, p_len * sizeof(uint32_t));
  memset(pinf, 0, p_len * sizeof(uint32_t));
  mul_karatsuba(a0, b0, k, p0, ktmp);
  mul_karatsuba(a2, b2, k, pinf, ktmp);

  add_slices(a0, k, a2, k, ta, m);
  add_slices(b0, k, b2, k, tb, m);

  add_slices(ta, m, a1, k, ea, m);
  add_slices(tb, m, b1, k, eb, m);
  mul_karatsuba(ea, eb, m, p1, ktmp);

  bool neg_a = signed_sub(ta, m, a1, k, ea, m);
  bool neg_b = signed_sub(tb, m, b1, k, eb, m);
  bool pm1_neg = (neg_a != neg_b);
  mul_karatsuba(ea, eb, m, pm1, ktmp);

  uint64_t ca = 0, cb = 0;
  for (size_t i = 0; i < m; i++) {
    uint64_t va0 = i < k ? a0[i] : 0ULL, va1 = i < k ? a1[i] : 0ULL, va2 = i < k ? a2[i] : 0ULL;
    uint64_t sa = va0 + (va1 << 1) + (va2 << 2) + ca;
    ea[i] = (uint32_t)(sa & 0xffffffffULL);
    ca = sa >> 32;
    uint64_t vb0 = i < k ? b0[i] : 0ULL, vb1 = i < k ? b1[i] : 0ULL, vb2 = i < k ? b2[i] : 0ULL;
    uint64_t sb = vb0 + (vb1 << 1) + (vb2 << 2) + cb;
    eb[i] = (uint32_t)(sb & 0xffffffffULL);
    cb = sb >> 32;
  }
  mul_karatsuba(ea, eb, m, p2, ktmp);

  if (pm1_neg) signed_sub(p1, p_len, pm1, p_len, r2, p_len);
  else add_slices(p1, p_len, pm1, p_len, r2, p_len);
  shr1(r2, p_len);
  sub_inplace(r2, p_len, p0, p_len);
  sub_inplace(r2, p_len, pinf, p_len);

  if (pm1_neg) add_slices(p1, p_len, pm1, p_len, r1, p_len);
  else signed_sub(p1, p_len, pm1, p_len, r1, p_len);
  shr1(r1, p_len);

  uint64_t c_sub = 0;
  for (size_t i = 0; i < p_len; i++) {
    uint64_t s = (uint64_t)p0[i] + ((uint64_t)r2[i] << 2) + ((uint64_t)pinf[i] << 4) + c_sub;
    r3[i] = (uint32_t)(s & 0xffffffffULL);
    c_sub = s >> 32;
  }
  signed_sub(p2, p_len, r3, p_len, r3, p_len);
  shr1(r3, p_len);
  sub_inplace(r3, p_len, r1, p_len);
  div_exact_3(r3, p_len);
  sub_inplace(r1, p_len, r3, p_len);

  memset(out, 0, n * 2 * sizeof(uint32_t));
  add_into(out, n * 2, p0, 2 * k, 0);
  add_into(out, n * 2, r1, p_len, k);
  add_into(out, n * 2, r2, p_len, 2 * k);
  add_into(out, n * 2, r3, p_len, 3 * k);
  add_into(out, n * 2, pinf, 2 * k, 4 * k);
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint32_t a[LIMB_COUNT], b[LIMB_COUNT];
  uint32_t out_t3[LIMB_COUNT * 2], out_sb[LIMB_COUNT * 2];
  uint32_t *scratch = calloc(8192, sizeof(uint32_t));
  uint64_t rng = 0x51a9d0017733ULL;
  uint64_t checksum = FNV_OFFSET;

  for (size_t tr = 0; tr < TRIALS; tr++) {
    for (size_t i = 0; i < LIMB_COUNT; i++) {
      rng = splitmix64(rng);
      a[i] = (uint32_t)(rng & 0xffffffffULL);
      b[i] = (uint32_t)(rng >> 32);
    }
    mul_toom3(a, b, LIMB_COUNT, out_t3, scratch);
    if ((tr % 50) == 0) {
      mul_schoolbook(a, LIMB_COUNT, b, LIMB_COUNT, out_sb);
      uint64_t mismatch = 0;
      for (size_t i = 0; i < LIMB_COUNT * 2; i++) {
        if (out_t3[i] != out_sb[i]) mismatch++;
      }
      checksum = fnv_mix(checksum, mismatch);
    }
    for (size_t i = 0; i < 16; i++) {
      size_t idx = (tr * 7 + i * 17) % (LIMB_COUNT * 2);
      checksum = fnv_mix(checksum, (uint64_t)out_t3[idx]);
    }
  }

  free(scratch);
  uint64_t t1 = clock_ns();
  printf("RESULT b0477_bigint_karatsuba_toom3 checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
