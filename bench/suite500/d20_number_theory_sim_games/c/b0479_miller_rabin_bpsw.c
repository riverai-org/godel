#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>

/* Suite500 Domain 20 (`b0479_miller_rabin_bpsw`): Deterministic 64-bit
   Miller-Rabin (7 Sinclair bases) + Baillie-PSW strong Lucas probable-prime
   test with 64-bit Montgomery modular arithmetic. */

enum { CANDIDATES = 30000 };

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

typedef struct {
  uint64_t n;
  uint64_t n_inv;
  uint64_t r2;
} Mont64;

static Mont64 mont64_new(uint64_t n) {
  uint64_t inv = 1ULL;
  for (int i = 0; i < 6; i++) inv *= (2ULL - n * inv);
  uint64_t n_inv = 0ULL - inv;
  uint64_t r = (0ULL - n) % n;
  for (int i = 0; i < 64; i++) {
    uint64_t dbl = r << 1;
    bool ov = (r >> 63) != 0ULL;
    r = (ov || dbl >= n) ? (dbl - n) : dbl;
  }
  Mont64 m = {n, n_inv, r};
  return m;
}

static inline uint64_t mont64_mul(Mont64 m, uint64_t a, uint64_t b) {
  unsigned __int128 p = (unsigned __int128)a * (unsigned __int128)b;
  uint64_t lo = (uint64_t)p;
  uint64_t hi = (uint64_t)(p >> 64);
  uint64_t q = lo * m.n_inv;
  unsigned __int128 mq = (unsigned __int128)q * (unsigned __int128)m.n;
  uint64_t mlo = (uint64_t)mq;
  uint64_t mhi = (uint64_t)(mq >> 64);
  uint64_t carry = (lo + mlo < lo) ? 1ULL : 0ULL;
  uint64_t t = hi + mhi + carry;
  bool ov = (t < hi) || (carry == 1ULL && hi + mhi == 0xffffffffffffffffULL);
  return (ov || t >= m.n) ? (t - m.n) : t;
}

static inline uint64_t mont64_to(Mont64 m, uint64_t a) { return mont64_mul(m, a % m.n, m.r2); }

static inline uint64_t mont64_add(Mont64 m, uint64_t a, uint64_t b) {
  uint64_t s = a + b;
  return (s < a || s >= m.n) ? (s - m.n) : s;
}

static inline uint64_t mont64_sub(Mont64 m, uint64_t a, uint64_t b) {
  return (a >= b) ? (a - b) : (a + (m.n - b));
}

static inline uint64_t mont64_half(Mont64 m, uint64_t a) {
  return ((a & 1ULL) == 0ULL) ? (a >> 1) : ((a >> 1) + (m.n >> 1) + 1ULL);
}

static uint64_t mont64_pow(Mont64 m, uint64_t base_m, uint64_t e) {
  uint64_t acc = mont64_to(m, 1ULL);
  uint64_t b = base_m;
  while (e != 0ULL) {
    if (e & 1ULL) acc = mont64_mul(m, acc, b);
    b = mont64_mul(m, b, b);
    e >>= 1;
  }
  return acc;
}

static bool is_perfect_square(uint64_t n) {
  uint64_t x = n, y = (x >> 1) + 1ULL;
  while (y < x) {
    x = y;
    y = (x + n / x) >> 1;
  }
  return x * x == n;
}

static int jacobi(int64_t a0, uint64_t n) {
  uint64_t a;
  if (a0 < 0) {
    uint64_t mag = ((uint64_t)(-a0)) % n;
    a = mag == 0ULL ? 0ULL : (n - mag);
  } else {
    a = ((uint64_t)a0) % n;
  }
  int res = 1;
  while (a != 0ULL) {
    while ((a & 1ULL) == 0ULL) {
      a >>= 1;
      uint64_t r = n & 7ULL;
      if (r == 3ULL || r == 5ULL) res = -res;
    }
    uint64_t tmp = a;
    a = n;
    n = tmp;
    if ((a & 3ULL) == 3ULL && (n & 3ULL) == 3ULL) res = -res;
    a %= n;
  }
  return (n == 1ULL) ? res : 0;
}

static bool miller_rabin_64(uint64_t n, Mont64 m) {
  uint64_t d = n - 1ULL;
  uint32_t s = 0;
  while ((d & 1ULL) == 0ULL) {
    d >>= 1;
    s++;
  }
  uint64_t one = mont64_to(m, 1ULL);
  uint64_t neg_one = mont64_to(m, n - 1ULL);
  static const uint64_t bases[7] = {2ULL, 325ULL, 9375ULL, 28178ULL, 450775ULL, 9780504ULL, 1795265022ULL};
  for (int bi = 0; bi < 7; bi++) {
    uint64_t a = bases[bi] % n;
    if (a == 0ULL) continue;
    uint64_t x = mont64_pow(m, mont64_to(m, a), d);
    if (x == one || x == neg_one) continue;
    bool witness = true;
    for (uint32_t r = 1; r < s; r++) {
      x = mont64_mul(m, x, x);
      if (x == neg_one) {
        witness = false;
        break;
      }
    }
    if (witness) return false;
  }
  return true;
}

static bool strong_lucas_64(uint64_t n, Mont64 m) {
  if (is_perfect_square(n)) return false;
  int64_t d_abs = 5, sign = 1, d_signed = 5;
  for (int k = 0; k < 64; k++) {
    d_signed = d_abs * sign;
    int j = jacobi(d_signed, n);
    if (j == -1) break;
    if (j == 0 && (uint64_t)d_abs < n) return false;
    d_abs += 2;
    sign = -sign;
  }
  int64_t q_signed = (1 - d_signed) / 4;
  uint64_t d_mod = d_signed < 0 ? (n - ((uint64_t)(-d_signed) % n)) : ((uint64_t)d_signed % n);
  uint64_t q_mod = q_signed < 0 ? (n - ((uint64_t)(-q_signed) % n)) : ((uint64_t)q_signed % n);
  uint64_t d_m = mont64_to(m, d_mod);
  uint64_t q_m = mont64_to(m, q_mod);

  uint64_t delta = n + 1ULL;
  uint32_t s = 0;
  while ((delta & 1ULL) == 0ULL) {
    delta >>= 1;
    s++;
  }
  int top = 63;
  while (top > 0 && ((delta >> top) & 1ULL) == 0ULL) top--;
  uint64_t u = mont64_to(m, 1ULL), v = mont64_to(m, 1ULL), qk = q_m;
  for (int bit = top - 1; bit >= 0; bit--) {
    u = mont64_mul(m, u, v);
    v = mont64_sub(m, mont64_mul(m, v, v), mont64_add(m, qk, qk));
    qk = mont64_mul(m, qk, qk);
    if ((delta >> bit) & 1ULL) {
      uint64_t u_new = mont64_half(m, mont64_add(m, u, v));
      uint64_t v_new = mont64_half(m, mont64_add(m, mont64_mul(m, d_m, u), v));
      u = u_new;
      v = v_new;
      qk = mont64_mul(m, qk, q_m);
    }
  }
  if (u == 0ULL || v == 0ULL) return true;
  for (uint32_t r = 1; r < s; r++) {
    v = mont64_sub(m, mont64_mul(m, v, v), mont64_add(m, qk, qk));
    qk = mont64_mul(m, qk, qk);
    if (v == 0ULL) return true;
  }
  return false;
}

static void is_prime_checked(uint64_t n, bool *out_mr, bool *out_luc) {
  if (n < 2ULL) {
    *out_mr = false;
    *out_luc = false;
    return;
  }
  static const uint64_t small[12] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
  for (int i = 0; i < 12; i++) {
    if (n == small[i]) {
      *out_mr = true;
      *out_luc = true;
      return;
    }
    if ((n % small[i]) == 0ULL) {
      *out_mr = false;
      *out_luc = false;
      return;
    }
  }
  Mont64 m = mont64_new(n);
  bool mr = miller_rabin_64(n, m);
  if (!mr) {
    *out_mr = false;
    *out_luc = false;
    return;
  }
  *out_mr = true;
  *out_luc = strong_lucas_64(n, m);
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t rng = 0x953b953b12345678ULL;
  uint64_t checksum = FNV_OFFSET;
  uint64_t primes = 0, agree = 0;

  for (size_t i = 0; i < CANDIDATES; i++) {
    rng = splitmix64(rng);
    uint64_t n = ((i % 4) == 0) ? ((rng & 0x3fffffffffffffffULL) | 0x2000000000000001ULL)
                                : ((rng & 0x00ffffffffffffffULL) | 0x0080000000000001ULL);
    bool mr = false, luc = false;
    is_prime_checked(n, &mr, &luc);
    if (mr) {
      primes++;
      checksum = fnv_mix(checksum, n);
    }
    if (mr == luc) agree++;
  }
  checksum = fnv_mix(checksum, primes);
  checksum = fnv_mix(checksum, agree);

  uint64_t t1 = clock_ns();
  printf("RESULT b0479_miller_rabin_bpsw checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
