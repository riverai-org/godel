#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 20 (`b0478_montgomery_cios_2048`): 2048-bit Montgomery CIOS
   modular exponentiation (64 x 32-bit limbs, RSA-scale arithmetic) with
   4-bit fixed-window exponentiation. */

enum { LIMBS = 64, NUM_EXPS = 4 };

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

static uint32_t mont_inv32(uint32_t n0) {
  uint32_t inv = 1U;
  for (int i = 0; i < 5; i++) inv *= (2U - n0 * inv);
  return 0U - inv;
}

typedef struct {
  uint32_t mod_n[LIMBS];
  uint32_t r2[LIMBS];
  uint32_t t[LIMBS + 2];
  uint32_t table[16 * LIMBS];
  uint32_t n0_inv;
} MontCtx;

static bool cmp_mod(const MontCtx *restrict ctx, const uint32_t *restrict a) {
  for (size_t i = LIMBS; i > 0;) {
    i--;
    if (a[i] != ctx->mod_n[i]) return a[i] >= ctx->mod_n[i];
  }
  return true;
}

static void sub_mod(const MontCtx *restrict ctx, uint32_t *restrict a) {
  int64_t borrow = 0;
  for (size_t i = 0; i < LIMBS; i++) {
    int64_t d = (int64_t)a[i] - (int64_t)ctx->mod_n[i] - borrow;
    if (d < 0) {
      a[i] = (uint32_t)(d + 4294967296LL);
      borrow = 1;
    } else {
      a[i] = (uint32_t)d;
      borrow = 0;
    }
  }
}

static void mont_init(MontCtx *restrict ctx, const uint32_t *restrict n_in) {
  memcpy(ctx->mod_n, n_in, LIMBS * sizeof(uint32_t));
  ctx->n0_inv = mont_inv32(ctx->mod_n[0]);
  memset(ctx->r2, 0, LIMBS * sizeof(uint32_t));
  ctx->r2[0] = 1U;
  for (size_t bit = 0; bit < LIMBS * 64; bit++) {
    uint32_t carry = 0;
    for (size_t i = 0; i < LIMBS; i++) {
      uint32_t v = ctx->r2[i];
      ctx->r2[i] = (v << 1) | carry;
      carry = v >> 31;
    }
    if (carry != 0U || cmp_mod(ctx, ctx->r2)) sub_mod(ctx, ctx->r2);
  }
}

static void mont_mul(MontCtx *restrict ctx, const uint32_t *restrict a, const uint32_t *restrict b,
                     uint32_t *restrict out) {
  uint32_t *restrict t = ctx->t;
  const uint32_t *restrict mod_n = ctx->mod_n;
  memset(t, 0, (LIMBS + 2) * sizeof(uint32_t));
  uint32_t n0p = ctx->n0_inv;

  for (size_t i = 0; i < LIMBS; i++) {
    uint64_t bi = (uint64_t)b[i];
    uint64_t c = 0;
    for (size_t j = 0; j < LIMBS; j++) {
      uint64_t s = (uint64_t)t[j] + (uint64_t)a[j] * bi + c;
      t[j] = (uint32_t)(s & 0xffffffffULL);
      c = s >> 32;
    }
    uint64_t s_hi = (uint64_t)t[LIMBS] + c;
    t[LIMBS] = (uint32_t)(s_hi & 0xffffffffULL);
    t[LIMBS + 1] = (uint32_t)(s_hi >> 32);

    uint64_t m = (uint64_t)(t[0] * n0p);
    uint64_t c2 = ((uint64_t)t[0] + m * (uint64_t)mod_n[0]) >> 32;
    for (size_t j = 1; j < LIMBS; j++) {
      uint64_t s = (uint64_t)t[j] + m * (uint64_t)mod_n[j] + c2;
      t[j - 1] = (uint32_t)(s & 0xffffffffULL);
      c2 = s >> 32;
    }
    uint64_t s1 = (uint64_t)t[LIMBS] + c2;
    t[LIMBS - 1] = (uint32_t)(s1 & 0xffffffffULL);
    t[LIMBS] = t[LIMBS + 1] + (uint32_t)(s1 >> 32);
  }

  if (t[LIMBS] != 0U || cmp_mod(ctx, t)) {
    int64_t borrow = 0;
    for (size_t i = 0; i < LIMBS; i++) {
      int64_t d = (int64_t)t[i] - (int64_t)mod_n[i] - borrow;
      if (d < 0) {
        out[i] = (uint32_t)(d + 4294967296LL);
        borrow = 1;
      } else {
        out[i] = (uint32_t)d;
        borrow = 0;
      }
    }
  } else {
    memcpy(out, t, LIMBS * sizeof(uint32_t));
  }
}

static void mod_pow(MontCtx *restrict ctx, const uint32_t *restrict base,
                    const uint32_t *restrict exp, size_t exp_len, uint32_t *restrict res) {
  uint32_t one[LIMBS];
  memset(one, 0, sizeof(one));
  one[0] = 1U;
  uint32_t acc[LIMBS], tmp[LIMBS], b_mont[LIMBS], prev[LIMBS], next[LIMBS];

  mont_mul(ctx, one, ctx->r2, prev);
  memcpy(ctx->table, prev, LIMBS * sizeof(uint32_t));
  memcpy(acc, prev, LIMBS * sizeof(uint32_t));
  mont_mul(ctx, base, ctx->r2, b_mont);
  for (size_t w = 1; w < 16; w++) {
    mont_mul(ctx, prev, b_mont, next);
    memcpy(ctx->table + w * LIMBS, next, LIMBS * sizeof(uint32_t));
    memcpy(prev, next, LIMBS * sizeof(uint32_t));
  }

  for (size_t li = exp_len; li > 0;) {
    li--;
    uint32_t word = exp[li];
    for (size_t nib = 0; nib < 8; nib++) {
      for (int s = 0; s < 4; s++) {
        mont_mul(ctx, acc, acc, tmp);
        memcpy(acc, tmp, LIMBS * sizeof(uint32_t));
      }
      uint32_t idx = (word >> ((7 - nib) * 4)) & 0xfU;
      if (idx != 0U) {
        mont_mul(ctx, acc, ctx->table + (size_t)idx * LIMBS, tmp);
        memcpy(acc, tmp, LIMBS * sizeof(uint32_t));
      }
    }
  }
  mont_mul(ctx, acc, one, res);
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint32_t mod_n[LIMBS], base[LIMBS], exp[16], out[LIMBS];
  MontCtx *ctx = malloc(sizeof(MontCtx));
  uint64_t rng = 0x2048c10599887766ULL;
  uint64_t checksum = FNV_OFFSET;

  for (size_t tr = 0; tr < NUM_EXPS; tr++) {
    for (size_t i = 0; i < LIMBS; i++) {
      rng = splitmix64(rng);
      mod_n[i] = (uint32_t)(rng & 0xffffffffULL);
      base[i] = (uint32_t)(rng >> 32);
    }
    mod_n[0] |= 1U;
    mod_n[LIMBS - 1] |= 0x80000000U;
    base[LIMBS - 1] &= 0x7fffffffU;
    for (size_t i = 0; i < 16; i++) {
      rng = splitmix64(rng);
      exp[i] = (uint32_t)(rng & 0xffffffffULL);
    }
    mont_init(ctx, mod_n);
    mod_pow(ctx, base, exp, 16, out);
    checksum = fnv_mix(checksum, (uint64_t)tr);
    for (size_t i = 0; i < LIMBS; i++) checksum = fnv_mix(checksum, (uint64_t)out[i]);
  }

  free(ctx);
  uint64_t t1 = clock_ns();
  printf("RESULT b0478_montgomery_cios_2048 checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
