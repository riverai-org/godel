#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 20 (`b0481_ext_gcd_garner_crt`): Extended Euclidean
   modular inverse + Garner mixed-radix Chinese Remainder Theorem (CRT)
   exact 512-bit BigInt reconstruction across 16 pairwise-coprime prime moduli. */

enum { NMOD = 16, TRIALS = 25000 };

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

static uint64_t mod_inv(uint64_t a, uint64_t m) {
  int64_t old_r = (int64_t)a, r = (int64_t)m;
  int64_t old_s = 1, s = 0;
  while (r != 0) {
    int64_t q = old_r / r;
    int64_t nr = old_r - q * r;
    old_r = r;
    r = nr;
    int64_t ns = old_s - q * s;
    old_s = s;
    s = ns;
  }
  int64_t mm = (int64_t)m;
  int64_t res = old_s % mm;
  return (uint64_t)(res < 0 ? res + mm : res);
}

typedef struct {
  uint64_t mods[NMOD];
  uint64_t inv_table[NMOD * NMOD];
  uint64_t radix[NMOD];
  uint32_t big[NMOD + 2];
  uint32_t prod[NMOD + 2];
} GarnerCrt;

static void crt_init(GarnerCrt *restrict crt) {
  static const uint64_t ps[NMOD] = {
      2147483647ULL, 2147483629ULL, 2147483587ULL, 2147483579ULL,
      2147483563ULL, 2147483549ULL, 2147483543ULL, 2147483497ULL,
      2147483489ULL, 2147483477ULL, 2147483423ULL, 2147483399ULL,
      2147483353ULL, 2147483323ULL, 2147483269ULL, 2147483249ULL};
  memcpy(crt->mods, ps, sizeof(ps));
  memset(crt->inv_table, 0, sizeof(crt->inv_table));
  for (size_t i = 0; i < NMOD; i++) {
    for (size_t j = 0; j < i; j++) {
      crt->inv_table[i * NMOD + j] = mod_inv(crt->mods[j], crt->mods[i]);
    }
  }
}

static void crt_reconstruct(GarnerCrt *restrict crt, const uint64_t *restrict rem,
                            uint64_t *out_lo, uint64_t *out_hi, uint64_t *out_ok) {
  for (size_t i = 0; i < NMOD; i++) {
    uint64_t mi = crt->mods[i];
    uint64_t x = rem[i];
    for (size_t j = 0; j < i; j++) {
      uint64_t rj = crt->radix[j] % mi;
      uint64_t diff = x >= rj ? (x - rj) : (x + mi - rj);
      x = (diff * crt->inv_table[i * NMOD + j]) % mi;
    }
    crt->radix[i] = x;
  }

  const size_t limbs = NMOD + 1;
  memset(crt->big, 0, limbs * sizeof(uint32_t));
  memset(crt->prod, 0, limbs * sizeof(uint32_t));
  crt->prod[0] = 1U;
  for (size_t i = 0; i < NMOD; i++) {
    uint64_t c = crt->radix[i];
    uint64_t carry = 0;
    for (size_t k = 0; k < limbs; k++) {
      uint64_t cur = (uint64_t)crt->big[k] + c * (uint64_t)crt->prod[k] + carry;
      crt->big[k] = (uint32_t)(cur & 0xffffffffULL);
      carry = cur >> 32;
    }
    uint64_t mi = crt->mods[i];
    uint64_t pc = 0;
    for (size_t k = 0; k < limbs; k++) {
      uint64_t cur = mi * (uint64_t)crt->prod[k] + pc;
      crt->prod[k] = (uint32_t)(cur & 0xffffffffULL);
      pc = cur >> 32;
    }
  }

  uint64_t ok = 0;
  for (int chk = 0; chk < 2; chk++) {
    size_t idx = chk == 0 ? 5 : (NMOD - 1);
    uint64_t m = crt->mods[idx];
    uint64_t acc = 0;
    for (size_t k = limbs; k > 0;) {
      k--;
      acc = ((acc << 32) | (uint64_t)crt->big[k]) % m;
    }
    if (acc == rem[idx]) ok++;
  }
  *out_lo = (uint64_t)crt->big[0] | ((uint64_t)crt->big[1] << 32);
  *out_hi = (uint64_t)crt->big[14] | ((uint64_t)crt->big[15] << 32);
  *out_ok = ok;
}

int main(void) {
  uint64_t t0 = clock_ns();
  GarnerCrt crt;
  crt_init(&crt);
  uint64_t rem[NMOD];
  uint64_t rng = 0x958c71deadbeef01ULL;
  uint64_t checksum = FNV_OFFSET, verified = 0;

  for (size_t tr = 0; tr < TRIALS; tr++) {
    for (size_t i = 0; i < NMOD; i++) {
      rng = splitmix64(rng);
      rem[i] = rng % crt.mods[i];
    }
    uint64_t lo = 0, hi = 0, ok = 0;
    crt_reconstruct(&crt, rem, &lo, &hi, &ok);
    verified += ok;
    checksum = fnv_mix(checksum, lo);
    checksum = fnv_mix(checksum, hi);
  }
  checksum = fnv_mix(checksum, verified);

  uint64_t t1 = clock_ns();
  printf("RESULT b0481_ext_gcd_garner_crt checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
